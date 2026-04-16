from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from common import ensure_dir, write_json


def file_sort_key(path: str) -> tuple[int, str]:
    match = re.search(r"fileid_(\d+)", path)
    return (int(match.group(1)) if match else 10**9, path)


def download(
    out_dir: Path,
    repo_id: str = "ltnghia/DNS-Challenge",
    source_prefix: str = "datasets/blind_test_set/",
    limit: int = 20,
) -> None:
    noisy_dir = ensure_dir(out_dir / "noisy")
    files = HfApi().list_repo_files(repo_id, repo_type="dataset")
    wav_files = sorted(
        [path for path in files if path.startswith(source_prefix) and path.lower().endswith(".wav")],
        key=file_sort_key,
    )
    if limit > 0:
        wav_files = wav_files[:limit]
    if not wav_files:
        raise RuntimeError(f"No wav files found under {source_prefix} in {repo_id}")

    manifest = []
    for idx, repo_path in enumerate(wav_files):
        local_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=repo_path,
        )
        uid = f"{idx:05d}"
        dst = noisy_dir / f"{uid}.wav"
        shutil.copyfile(local_path, dst)
        manifest.append(
            {
                "uid": uid,
                "noisy": str(dst),
                "source": repo_id,
                "source_path": repo_path,
                "has_clean_reference": False,
            }
        )

    write_json(out_dir / "manifest.json", manifest)
    print(f"Downloaded {len(manifest)} DNS noisy-only samples to {out_dir}")
    print("DNS blind/test samples do not include clean references; use DNSMOS-only evaluation.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DNS-Challenge blind/test noisy-only wavs.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-id", default="ltnghia/DNS-Challenge")
    parser.add_argument("--source-prefix", default="datasets/blind_test_set/")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    download(
        out_dir=Path(args.out_dir),
        repo_id=args.repo_id,
        source_prefix=args.source_prefix,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()

