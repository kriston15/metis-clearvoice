# Speech Enhancement Comparison

This folder compares Metis SE and ClearerVoice-Studio on the same paired
clean/noisy wave files.

Run all commands from the Amphion repository root:

```powershell
cd C:\Code-Workspace\Amphion
```

## 1. Prepare Paired Data

Use any dataset that has matching clean and noisy files. For DNS, use a paired
synthetic/dev set rather than a blind test set, because objective metrics need a
clean reference.

If you do not have a paired dataset yet, download a small VoiceBank-DEMAND split:

```powershell
pip install datasets

python experiments\se_compare\download_voicebank.py `
  --out-dir experiments\se_compare\runs\voicebank_small\data `
  --split test `
  --limit 20
```

For DNS-Challenge blind/test data, only noisy audio is available in this HF
mirror. Use it for DNSMOS-only evaluation:

```powershell
python experiments\se_compare\download_dns.py `
  --out-dir experiments\se_compare\runs\dns_small\data `
  --limit 20
```

```powershell
python experiments\se_compare\prepare_pairs.py `
  --clean-dir path\to\clean_wavs `
  --noisy-dir path\to\noisy_wavs `
  --out-dir experiments\se_compare\runs\dns_small\data `
  --limit 20 `
  --sample-rate 16000
```

The output layout is:

```text
runs/dns_small/data/clean/*.wav
runs/dns_small/data/noisy/*.wav
```

## 2. Run Metis

```powershell
python experiments\se_compare\run_metis_se.py `
  --input-dir experiments\se_compare\runs\dns_small\data\noisy `
  --output-dir experiments\se_compare\runs\dns_small\outputs\metis `
  --n-timesteps 10 `
  --cfg 0.0
```

## 3. Run ClearerVoice

Install or clone ClearerVoice-Studio separately. The wrapper can use either an
installed `clearvoice` package or a repo path:

```powershell
git clone https://github.com/modelscope/ClearerVoice-Studio.git third_party\ClearerVoice-Studio
```

Then run:

```powershell
python experiments\se_compare\run_clearervoice_se.py `
  --input-dir experiments\se_compare\runs\dns_small\data\noisy `
  --output-dir experiments\se_compare\runs\dns_small\outputs\clearervoice `
  --clearvoice-repo third_party\ClearerVoice-Studio `
  --model-name MossFormer2_SE_48K
```

## 4. Evaluate

```powershell
python experiments\se_compare\evaluate.py `
  --ref-dir experiments\se_compare\runs\dns_small\data\clean `
  --systems metis=experiments\se_compare\runs\dns_small\outputs\metis clearervoice=experiments\se_compare\runs\dns_small\outputs\clearervoice `
  --dump-dir experiments\se_compare\runs\dns_small\scores `
  --metrics si_sdr si_snr dnsmos `
  --sample-rate 16000
```

The evaluator writes one `result.json` per system and a combined
`summary.json`.

`dnsmos` is non-intrusive and is expanded to `dnsmos_sig`,
`dnsmos_bak`, and `dnsmos_ovrl`. It scores the enhanced output only.
If `pretrained/dnsmos/sig_bak_ovr.onnx` is missing, add
`--download-dnsmos` or pass `--dnsmos-model`.

`pesq` and `stoi` are supported too, but they need optional packages:
`pypesq` for PESQ and `pystoi` or `torchmetrics` for STOI.

## One Command

If data is already prepared, run:

```powershell
python experiments\se_compare\run_pipeline.py `
  --download-dataset voicebank `
  --run-dir experiments\se_compare\runs\dns_small `
  --limit 20 `
  --metrics si_sdr si_snr dnsmos `
  --clearvoice-repo third_party\ClearerVoice-Studio `
  --overwrite
```

DNS noisy-only run:

```powershell
python experiments\se_compare\run_pipeline.py `
  --download-dataset dns `
  --run-dir experiments\se_compare\runs\dns_small `
  --limit 20 `
  --metrics dnsmos `
  --clearvoice-repo third_party\ClearerVoice-Studio `
  --overwrite
```

Inference timing is written to:

```text
runs/<name>/benchmarks/metis.json
runs/<name>/benchmarks/clearervoice.json
```

Each file contains total audio duration, total processing duration, RTF, and
per-file timing. Use `--overwrite` when benchmarking so existing outputs are
recomputed instead of skipped.

Or use local paired data:

```powershell
python experiments\se_compare\run_pipeline.py `
  --clean-dir path\to\clean_wavs `
  --noisy-dir path\to\noisy_wavs `
  --run-dir experiments\se_compare\runs\local_small `
  --limit 20
```

Use `--skip-clearervoice` if ClearerVoice is not installed yet.
