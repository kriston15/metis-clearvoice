from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import audio_duration_seconds, ensure_dir, list_audio_files, now_seconds, summarize_benchmark, write_json


def add_clearvoice_repo(clearvoice_repo: str | None) -> None:
    if not clearvoice_repo:
        return
    repo = Path(clearvoice_repo).resolve()
    candidates = [repo, repo / "clearvoice"]
    for candidate in candidates:
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch ClearerVoice speech enhancement inference.")
    parser.add_argument("--input-dir", required=True, help="Folder of noisy wav files.")
    parser.add_argument("--output-dir", required=True, help="Folder for enhanced wav files.")
    parser.add_argument("--clearvoice-repo", default=None, help="Optional ClearerVoice-Studio repo path.")
    parser.add_argument("--model-name", default="MossFormerGAN_SE_16K")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--benchmark-json", default=None, help="Path to write inference timing JSON.")
    args = parser.parse_args()

    add_clearvoice_repo(args.clearvoice_repo)
    try:
        from clearvoice import ClearVoice
    except Exception as exc:
        raise RuntimeError(
            "Could not import clearvoice. Install ClearerVoice-Studio or pass "
            "--clearvoice-repo third_party/ClearerVoice-Studio."
        ) from exc

    input_files = list_audio_files(args.input_dir)
    if not input_files:
        raise RuntimeError(f"No audio files found in {args.input_dir}")

    from tqdm import tqdm

    output_dir = ensure_dir(args.output_dir)
    enhancer = ClearVoice(task="speech_enhancement", model_names=[args.model_name])
    benchmark_records = []

    for src in tqdm(input_files, desc="ClearerVoice SE"):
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
        output_wav = enhancer(input_path=str(src), online_write=False)
        enhancer.write(output_wav, output_path=str(dst))
        elapsed = now_seconds() - start
        if not dst.exists():
            raise RuntimeError(f"ClearerVoice finished but did not write {dst}")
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
    write_json(benchmark_path, summarize_benchmark("clearervoice", benchmark_records))
    print(f"Wrote ClearerVoice outputs to {output_dir}")
    print(f"Wrote ClearerVoice benchmark to {benchmark_path}")


if __name__ == "__main__":
    main()
