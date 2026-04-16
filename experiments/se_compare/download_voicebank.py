from __future__ import annotations

import argparse
import io
from pathlib import Path

import soundfile as sf

from common import ensure_dir, write_json

'''
download_voicebank.py `
  --out-dir experiments\se_compare\runs\voicebank_small\data `
  --split test `
  --limit 20
'''

def audio_array(value):
    if isinstance(value, dict):
        if "array" in value:
            return value["array"], value.get("sampling_rate")
        if "bytes" in value:
            audio, sampling_rate = sf.read(io.BytesIO(value["bytes"]))
            return audio, sampling_rate
    raise TypeError(f"Unsupported audio value: {type(value)}")


def pick_columns(row: dict, clean_column: str | None, noisy_column: str | None) -> tuple[str, str]:
    if clean_column and noisy_column:
        return clean_column, noisy_column

    keys = list(row.keys())
    clean_candidates = [k for k in keys if "clean" in k.lower()]
    noisy_candidates = [k for k in keys if "noisy" in k.lower() or "noise" in k.lower()]
    if not clean_candidates or not noisy_candidates:
        raise RuntimeError(
            "Could not infer clean/noisy columns from dataset row. "
            f"Columns are: {keys}. Pass --clean-column and --noisy-column."
        )
    return clean_column or clean_candidates[0], noisy_column or noisy_candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a small paired VoiceBank-DEMAND split from Hugging Face.")
    parser.add_argument("--out-dir", required=True, help="Output folder containing clean/ and noisy/.")
    parser.add_argument("--repo-id", default="JacobLinCool/VoiceBank-DEMAND-16k")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--clean-column", default=None)
    parser.add_argument("--noisy-column", default=None)
    args = parser.parse_args()

    try:
        from datasets import Audio, load_dataset
    except Exception as exc:
        raise RuntimeError(
            "Downloading VoiceBank-DEMAND from Hugging Face requires datasets. "
            "Install it in the active environment: pip install datasets"
        ) from exc

    out_dir = Path(args.out_dir)
    clean_dir = ensure_dir(out_dir / "clean")
    noisy_dir = ensure_dir(out_dir / "noisy")

    clean_column = args.clean_column or "clean"
    noisy_column = args.noisy_column or "noisy"
    dataset = load_dataset(args.repo_id, split=args.split, streaming=True)

    dataset = dataset.cast_column(clean_column, Audio(decode=False))
    dataset = dataset.cast_column(noisy_column, Audio(decode=False))

    manifest = []
    for idx, row in enumerate(dataset):
        if idx >= args.limit:
            break
        clean, clean_sr = audio_array(row[clean_column])
        noisy, noisy_sr = audio_array(row[noisy_column])
        uid = f"{idx:05d}"
        clean_path = clean_dir / f"{uid}.wav"
        noisy_path = noisy_dir / f"{uid}.wav"
        if hasattr(clean, "ndim") and clean.ndim > 1:
            clean = clean.mean(axis=1)
        if hasattr(noisy, "ndim") and noisy.ndim > 1:
            noisy = noisy.mean(axis=1)
        sf.write(clean_path, clean, clean_sr or 16000)
        sf.write(noisy_path, noisy, noisy_sr or 16000)
        manifest.append(
            {
                "uid": uid,
                "clean": str(clean_path),
                "noisy": str(noisy_path),
                "clean_column": clean_column,
                "noisy_column": noisy_column,
                "source": args.repo_id,
                "split": args.split,
            }
        )

    if not manifest:
        raise RuntimeError("No samples were downloaded.")
    write_json(out_dir / "manifest.json", manifest)
    print(f"Downloaded {len(manifest)} paired samples to {out_dir}")


if __name__ == "__main__":
    main()
