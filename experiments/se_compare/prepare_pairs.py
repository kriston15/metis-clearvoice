from __future__ import annotations

import argparse
from pathlib import Path

from common import ensure_dir, find_pairs, write_json


def write_mono_wav(src: Path, dst: Path, sample_rate: int) -> None:
    import librosa
    import soundfile as sf

    wav, _ = librosa.load(src, sr=sample_rate, mono=True)
    sf.write(dst, wav, sample_rate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare paired clean/noisy wavs for SE evaluation.")
    parser.add_argument("--clean-dir", required=True, help="Folder containing clean reference wavs.")
    parser.add_argument("--noisy-dir", required=True, help="Folder containing noisy input wavs.")
    parser.add_argument("--out-dir", required=True, help="Output folder containing clean/ and noisy/.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of pairs. 0 means all.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Output sample rate.")
    args = parser.parse_args()

    pairs = find_pairs(args.clean_dir, args.noisy_dir)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    if not pairs:
        raise RuntimeError("No paired files found. File stems must match after clean/noisy prefixes are removed.")

    from tqdm import tqdm

    out_dir = Path(args.out_dir)
    clean_out = ensure_dir(out_dir / "clean")
    noisy_out = ensure_dir(out_dir / "noisy")

    manifest = []
    for idx, (clean_path, noisy_path, key) in enumerate(tqdm(pairs, desc="Preparing pairs")):
        uid = f"{idx:05d}_{key}"
        clean_dst = clean_out / f"{uid}.wav"
        noisy_dst = noisy_out / f"{uid}.wav"
        write_mono_wav(clean_path, clean_dst, args.sample_rate)
        write_mono_wav(noisy_path, noisy_dst, args.sample_rate)
        manifest.append(
            {
                "uid": uid,
                "clean_src": str(clean_path),
                "noisy_src": str(noisy_path),
                "clean": str(clean_dst),
                "noisy": str(noisy_dst),
            }
        )

    write_json(out_dir / "manifest.json", manifest)
    print(f"Prepared {len(manifest)} pairs under {out_dir}")


if __name__ == "__main__":
    main()
