from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common import ensure_dir, set_working_directory_to_repo


def resolve_python(explicit_python: str | None) -> str:
    if explicit_python:
        return str(Path(explicit_python).resolve())

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        conda_python = Path(conda_prefix) / "python.exe"
        if conda_python.exists():
            return str(conda_python)
        conda_python = Path(conda_prefix) / "bin" / "python"
        if conda_python.exists():
            return str(conda_python)

    return sys.executable


def run(cmd: list[str], cwd: Path) -> None:
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(cwd))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare data, run SE systems, and evaluate.")
    parser.add_argument("--clean-dir", default=None)
    parser.add_argument("--noisy-dir", default=None)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--download-dataset", choices=["voicebank", "dns"], default=None)
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--n-timesteps", type=int, default=10)
    parser.add_argument("--cfg", type=float, default=0.0)
    parser.add_argument("--clearvoice-repo", default=None)
    parser.add_argument("--clearvoice-model", default="MossFormerGAN_SE_16K")
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--skip-metis", action="store_true")
    parser.add_argument("--skip-clearervoice", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--python", default=None, help="Python executable used for child scripts.")
    args = parser.parse_args()

    root = set_working_directory_to_repo()
    python_exe = resolve_python(args.python)
    print(f"Using child Python: {python_exe}")
    run_dir = ensure_dir(args.run_dir)
    data_dir = run_dir / "data"
    metis_out = run_dir / "outputs" / "metis"
    cv_out = run_dir / "outputs" / "clearervoice"
    scores_dir = run_dir / "scores"

    if args.download_dataset == "voicebank":
        prepare_cmd = [
            python_exe,
            str(root / "experiments/se_compare/download_voicebank.py"),
            "--out-dir",
            str(data_dir),
            "--split",
            args.dataset_split,
            "--limit",
            str(args.limit),
        ]
        eval_ref_dir = data_dir / "clean"
    elif args.download_dataset == "dns":
        prepare_cmd = [
            python_exe,
            str(root / "experiments/se_compare/download_dns.py"),
            "--out-dir",
            str(data_dir),
            "--limit",
            str(args.limit),
        ]
        eval_ref_dir = data_dir / "noisy"
    else:
        if not args.clean_dir or not args.noisy_dir:
            raise RuntimeError("Pass --clean-dir/--noisy-dir or use --download-dataset voicebank.")
        prepare_cmd = [
            python_exe,
            str(root / "experiments/se_compare/prepare_pairs.py"),
            "--clean-dir",
            args.clean_dir,
            "--noisy-dir",
            args.noisy_dir,
            "--out-dir",
            str(data_dir),
            "--limit",
            str(args.limit),
            "--sample-rate",
            str(args.sample_rate),
        ]
        eval_ref_dir = data_dir / "clean"
    run(prepare_cmd, cwd=root)
    metrics = args.metrics
    if metrics is None:
        metrics = ["dnsmos"] if args.download_dataset == "dns" else ["si_sdr", "si_snr", "dnsmos"]
    if args.download_dataset == "dns" and any(metric.lower() not in {"dnsmos", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"} for metric in metrics):
        raise RuntimeError("DNS blind/test data has no clean reference. Use --metrics dnsmos only.")

    systems = []
    if not args.skip_metis:
        metis_cmd = [
            python_exe,
            str(root / "experiments/se_compare/run_metis_se.py"),
            "--input-dir",
            str(data_dir / "noisy"),
            "--output-dir",
            str(metis_out),
            "--n-timesteps",
            str(args.n_timesteps),
            "--cfg",
            str(args.cfg),
            "--benchmark-json",
            str(run_dir / "benchmarks" / "metis.json"),
        ]
        if args.overwrite:
            metis_cmd.append("--overwrite")
        run(metis_cmd, cwd=root)
        systems.append(f"metis={metis_out}")

    if not args.skip_clearervoice:
        cv_cmd = [
            python_exe,
            str(root / "experiments/se_compare/run_clearervoice_se.py"),
            "--input-dir",
            str(data_dir / "noisy"),
            "--output-dir",
            str(cv_out),
            "--model-name",
            args.clearvoice_model,
            "--benchmark-json",
            str(run_dir / "benchmarks" / "clearervoice.json"),
        ]
        if args.clearvoice_repo:
            cv_cmd.extend(["--clearvoice-repo", args.clearvoice_repo])
        if args.overwrite:
            cv_cmd.append("--overwrite")
        run(cv_cmd, cwd=root)
        systems.append(f"clearervoice={cv_out}")

    if systems:
        run(
            [
                python_exe,
                str(root / "experiments/se_compare/evaluate.py"),
                "--ref-dir",
                str(eval_ref_dir),
                "--systems",
                *systems,
                "--dump-dir",
                str(scores_dir),
                "--metrics",
                *metrics,
                "--sample-rate",
                str(args.sample_rate),
                "--download-dnsmos",
            ]
            ,
            cwd=root,
        )


if __name__ == "__main__":
    main()
