from __future__ import annotations

import argparse
import math
from pathlib import Path

from common import ensure_dir, list_audio_files, repo_root, require_files, set_working_directory_to_repo, write_json


METRIC_ALIASES = {
    "pesq": "pesq",
    "stoi": "stoi",
    "si_sdr": "si_sdr",
    "sisdr": "si_sdr",
    "si_snr": "si_snr",
    "sisnr": "si_snr",
    "dnsmos": "dnsmos",
    "dnsmos_sig": "dnsmos_sig",
    "dnsmos_bak": "dnsmos_bak",
    "dnsmos_ovrl": "dnsmos_ovrl",
}

DNSMOS_METRICS = {"dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"}


def align_audio(ref, deg, method: str):
    if len(ref) == len(deg):
        return ref, deg
    if method == "cut":
        length = min(len(ref), len(deg))
        return ref[:length], deg[:length]
    if method == "dtw":
        import librosa
        import numpy as np

        _, wp = librosa.sequence.dtw(ref, deg, backtrack=True)
        return np.asarray([ref[i] for i, _ in wp]), np.asarray([deg[j] for _, j in wp])
    raise ValueError(f"Unsupported align method: {method}")


def load_pair(ref_path: Path, deg_path: Path, sample_rate: int, align_method: str):
    import librosa

    ref, _ = librosa.load(ref_path, sr=sample_rate, mono=True)
    deg, _ = librosa.load(deg_path, sr=sample_rate, mono=True)
    return align_audio(ref, deg, align_method)


def si_projection_score(ref, deg, zero_mean: bool) -> float:
    import numpy as np

    eps = 1e-8
    ref = np.asarray(ref, dtype=np.float64)
    deg = np.asarray(deg, dtype=np.float64)
    if zero_mean:
        ref = ref - np.mean(ref)
        deg = deg - np.mean(deg)
    target = np.dot(deg, ref) * ref / (np.dot(ref, ref) + eps)
    noise = deg - target
    return float(10.0 * np.log10((np.sum(target**2) + eps) / (np.sum(noise**2) + eps)))


def resolve_dnsmos_model(model_path: str | None, download: bool) -> Path:
    candidates = []
    if model_path:
        candidates.append(Path(model_path))
    candidates.extend(
        [
            repo_root() / "pretrained" / "dnsmos" / "sig_bak_ovr.onnx",
            repo_root() / "pretrained" / "dnsmos" / "model_v8.onnx",
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    target = candidates[0] if model_path else repo_root() / "pretrained" / "dnsmos" / "sig_bak_ovr.onnx"
    if not download:
        raise FileNotFoundError(
            "DNSMOS model not found. Pass --dnsmos-model path\\to\\sig_bak_ovr.onnx "
            "or add --download-dnsmos to download it into pretrained\\dnsmos."
        )

    from huggingface_hub import hf_hub_download

    ensure_dir(target.parent)
    downloaded = hf_hub_download(
        repo_id="Vyvo-Research/dnsmos",
        filename="sig_bak_ovr.onnx",
        local_dir=str(target.parent),
        local_dir_use_symlinks=False,
    )
    return Path(downloaded)


def build_dnsmos_scorer(model_path: str | None, download: bool, device: str):
    from preprocessors.Emilia.models.dnsmos import ComputeScore

    resolved = resolve_dnsmos_model(model_path, download)
    return ComputeScore(str(resolved), device=device)


def compute_metric(
    metric: str,
    ref_path: Path,
    deg_path: Path,
    sample_rate: int,
    align_method: str,
    dnsmos_scorer=None,
    dnsmos_cache: dict[str, dict] | None = None,
) -> float:
    if metric in DNSMOS_METRICS:
        if dnsmos_scorer is None:
            raise RuntimeError("DNSMOS scorer was not initialized.")
        cache_key = str(deg_path)
        if dnsmos_cache is not None and cache_key in dnsmos_cache:
            score = dnsmos_cache[cache_key]
        else:
            score = dnsmos_scorer(str(deg_path), sampling_rate=sample_rate, is_personalized_MOS=False)
            if dnsmos_cache is not None:
                dnsmos_cache[cache_key] = score
        key = {
            "dnsmos_sig": "SIG",
            "dnsmos_bak": "BAK",
            "dnsmos_ovrl": "OVRL",
        }[metric]
        return float(score[key])

    if metric == "pesq":
        try:
            from pypesq import pesq
        except Exception as exc:
            raise RuntimeError("PESQ requires pypesq. Install it or remove pesq from --metrics.") from exc
        ref, deg = load_pair(ref_path, deg_path, 16000, align_method)
        return float(pesq(ref, deg, 16000))

    if metric == "stoi":
        ref, deg = load_pair(ref_path, deg_path, sample_rate, align_method)
        try:
            from pystoi import stoi

            return float(stoi(ref, deg, sample_rate, extended=False))
        except Exception:
            pass
        try:
            import torch
            from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

            scorer = ShortTimeObjectiveIntelligibility(sample_rate, extended=False)
            return float(scorer(torch.from_numpy(deg), torch.from_numpy(ref)).detach().cpu().item())
        except Exception as exc:
            raise RuntimeError("STOI requires pystoi or torchmetrics. Install one or remove stoi from --metrics.") from exc

    ref, deg = load_pair(ref_path, deg_path, sample_rate, align_method)
    if metric == "si_sdr":
        return si_projection_score(ref, deg, zero_mean=False)
    if metric == "si_snr":
        return si_projection_score(ref, deg, zero_mean=True)
    raise ValueError(f"Unsupported metric: {metric}")


def parse_systems(values: list[str]) -> dict[str, Path]:
    systems = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"System must be name=folder, got: {value}")
        name, folder = value.split("=", 1)
        systems[name] = Path(folder)
    return systems


def paired_files(ref_dir: Path, deg_dir: Path) -> list[tuple[Path, Path]]:
    refs = list_audio_files(ref_dir)
    pairs = [(ref, deg_dir / f"{ref.stem}.wav") for ref in refs]
    require_files([deg for _, deg in pairs], f"generated files for {deg_dir}")
    return pairs


def evaluate_system(
    ref_dir: Path,
    deg_dir: Path,
    metrics: list[str],
    sample_rate: int,
    align_method: str,
    dnsmos_scorer=None,
) -> dict[str, object]:
    import numpy as np
    from tqdm import tqdm

    pairs = paired_files(ref_dir, deg_dir)
    dnsmos_cache: dict[str, dict] = {}
    result: dict[str, object] = {"num_files": len(pairs)}
    for metric in metrics:
        scores = []
        for ref, deg in tqdm(pairs, desc=f"{deg_dir.name}:{metric}", leave=False):
            score = compute_metric(
                metric,
                ref,
                deg,
                sample_rate,
                align_method,
                dnsmos_scorer=dnsmos_scorer,
                dnsmos_cache=dnsmos_cache,
            )
            if score is None:
                continue
            score_float = float(score)
            if not math.isnan(score_float):
                scores.append(score_float)
        arr = np.asarray(scores, dtype=np.float64)
        result[metric] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "std": float(arr.std()) if len(arr) else None,
            "count": int(len(arr)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SE systems with paired clean/enhanced wavs.")
    parser.add_argument("--ref-dir", required=True, help="Folder of clean reference wavs.")
    parser.add_argument("--systems", required=True, nargs="+", help="System folders as name=path.")
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--metrics", nargs="+", default=["si_sdr", "si_snr"])
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--align-method", choices=["cut", "dtw"], default="cut")
    parser.add_argument("--dnsmos-model", default=None, help="Path to DNSMOS sig_bak_ovr.onnx/model_v8.onnx.")
    parser.add_argument("--download-dnsmos", action="store_true", help="Download DNSMOS ONNX model if missing.")
    parser.add_argument("--dnsmos-device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    set_working_directory_to_repo()
    metrics = []
    for metric in args.metrics:
        canonical = METRIC_ALIASES[metric.lower()]
        if canonical == "dnsmos":
            metrics.extend(["dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"])
        else:
            metrics.append(canonical)
    metrics = list(dict.fromkeys(metrics))
    systems = parse_systems(args.systems)
    dump_dir = ensure_dir(args.dump_dir)
    dnsmos_scorer = None
    if any(metric in DNSMOS_METRICS for metric in metrics):
        dnsmos_scorer = build_dnsmos_scorer(args.dnsmos_model, args.download_dnsmos, args.dnsmos_device)

    summary = {}
    for name, deg_dir in systems.items():
        result = evaluate_system(
            Path(args.ref_dir),
            deg_dir,
            metrics,
            args.sample_rate,
            args.align_method,
            dnsmos_scorer=dnsmos_scorer,
        )
        write_json(dump_dir / name / "result.json", result)
        summary[name] = result

    write_json(dump_dir / "summary.json", summary)
    print(f"Wrote evaluation summary to {dump_dir / 'summary.json'}")
    for name, result in summary.items():
        line = [name]
        for metric in metrics:
            value = result[metric]["mean"]
            line.append(f"{metric}={value:.4f}" if value is not None else f"{metric}=nan")
        print("  ".join(line))


if __name__ == "__main__":
    main()
