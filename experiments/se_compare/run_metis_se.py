from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    audio_duration_seconds,
    ensure_dir,
    list_audio_files,
    now_seconds,
    set_working_directory_to_repo,
    summarize_benchmark,
    write_json,
)


def build_metis(device: str):
    from huggingface_hub import snapshot_download

    from models.tts.metis.metis import Metis
    from utils.util import load_config

    def resolve_or_download(local_path: str, repo_id: str, allow_patterns: list[str], local_dir: str) -> str:
        if Path(local_path).exists():
            return local_path
        ckpt_dir = snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            local_dir=local_dir,
            allow_patterns=allow_patterns,
        )
        return str(Path(ckpt_dir) / local_path.replace("./models/tts/metis/ckpt/", ""))

    metis_cfg = load_config("./models/tts/metis/config/se.json")
    base_ckpt_path = resolve_or_download(
        "./models/tts/metis/ckpt/metis_base/model.safetensors",
        "amphion/metis",
        ["metis_base/model.safetensors"],
        "./models/tts/metis/ckpt",
    )
    lora_ckpt_path = resolve_or_download(
        "./models/tts/metis/ckpt/metis_se/metis_se_lora_32.safetensors",
        "amphion/metis",
        ["metis_se/metis_se_lora_32.safetensors"],
        "./models/tts/metis/ckpt",
    )
    adapter_ckpt_path = resolve_or_download(
        "./models/tts/metis/ckpt/metis_se/metis_se_lora_32_adapter.safetensors",
        "amphion/metis",
        ["metis_se/metis_se_lora_32_adapter.safetensors"],
        "./models/tts/metis/ckpt",
    )

    return Metis(
        base_ckpt_path=base_ckpt_path,
        lora_ckpt_path=lora_ckpt_path,
        adapter_ckpt_path=adapter_ckpt_path,
        cfg=metis_cfg,
        device=device,
        model_type="se",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch Metis speech enhancement inference.")
    parser.add_argument("--input-dir", required=True, help="Folder of noisy wav files.")
    parser.add_argument("--output-dir", required=True, help="Folder for enhanced wav files.")
    parser.add_argument("--device", default=None, help="Torch device. Defaults to cuda:0 if available, else cpu.")
    parser.add_argument("--n-timesteps", type=int, default=10)
    parser.add_argument("--cfg", type=float, default=0.0)
    parser.add_argument("--sample-rate", type=int, default=16000, help="Metis output sample rate.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--benchmark-json", default=None, help="Path to write inference timing JSON.")
    args = parser.parse_args()

    import soundfile as sf
    import torch
    from tqdm import tqdm

    set_working_directory_to_repo()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    input_files = list_audio_files(args.input_dir)
    if not input_files:
        raise RuntimeError(f"No audio files found in {args.input_dir}")

    output_dir = ensure_dir(args.output_dir)
    metis = build_metis(device)
    benchmark_records = []

    for src in tqdm(input_files, desc="Metis SE"):
        dst = output_dir / f"{src.stem}.wav"
        if dst.exists() and not args.overwrite:
            benchmark_records.append(
                {
                    "file": src.name,
                    "input": str(src),
                    "output": str(dst),
                    "audio_seconds": audio_duration_seconds(src),
                    "processing_seconds": 0.0,
                    "rtf": 0.0,
                    "skipped": True,
                }
            )
            continue
        audio_seconds = audio_duration_seconds(src)
        start = now_seconds()
        enhanced = metis(
            source_speech_path=str(src),
            cfg=args.cfg,
            n_timesteps=args.n_timesteps,
            model_type="se",
        )
        elapsed = now_seconds() - start
        metis_native_sr = 24000
        sf.write(dst, enhanced, metis_native_sr)
        benchmark_records.append(
            {
                "file": src.name,
                "input": str(src),
                "output": str(dst),
                "audio_seconds": audio_seconds,
                "processing_seconds": elapsed,
                "rtf": elapsed / audio_seconds if audio_seconds > 0 else None,
                "skipped": False,
            }
        )

    benchmark_path = Path(args.benchmark_json) if args.benchmark_json else output_dir / "benchmark.json"
    write_json(benchmark_path, summarize_benchmark("metis", benchmark_records))
    print(f"Wrote Metis outputs to {output_dir}")
    print(f"Wrote Metis benchmark to {benchmark_path}")


if __name__ == "__main__":
    main()
