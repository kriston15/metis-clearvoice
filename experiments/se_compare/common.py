from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable


WAV_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def add_repo_to_path() -> Path:
    root = repo_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_audio_files(path: str | Path) -> list[Path]:
    root = Path(path)
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in WAV_EXTENSIONS]
    return sorted(files)


def normalize_pair_key(path: Path) -> str:
    stem = path.stem.lower()
    prefixes = (
        "clean_",
        "noisy_",
        "noise_",
        "clnsp",
        "noisysp",
        "clean",
        "noisy",
    )
    for prefix in prefixes:
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    return stem.strip("_-. ")


def find_pairs(clean_dir: str | Path, noisy_dir: str | Path) -> list[tuple[Path, Path, str]]:
    clean_files = {normalize_pair_key(p): p for p in list_audio_files(clean_dir)}
    noisy_files = {normalize_pair_key(p): p for p in list_audio_files(noisy_dir)}
    keys = sorted(set(clean_files).intersection(noisy_files))
    return [(clean_files[k], noisy_files[k], k) for k in keys]


def write_json(path: str | Path, data: object) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def audio_duration_seconds(path: str | Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    if info.samplerate <= 0:
        return 0.0
    return float(info.frames) / float(info.samplerate)


def summarize_benchmark(model_name: str, records: list[dict]) -> dict:
    total_audio = sum(float(item["audio_seconds"]) for item in records)
    total_processing = sum(float(item["processing_seconds"]) for item in records)
    return {
        "model": model_name,
        "num_files": len(records),
        "total_audio_seconds": total_audio,
        "total_processing_seconds": total_processing,
        "rtf": total_processing / total_audio if total_audio > 0 else None,
        "files": records,
    }


def now_seconds() -> float:
    return time.perf_counter()


def require_files(paths: Iterable[Path], label: str) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing {label} files:\n{preview}")


def set_working_directory_to_repo() -> Path:
    root = add_repo_to_path()
    os.chdir(root)
    return root
