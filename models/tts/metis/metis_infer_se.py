# Copyright (c) 2024 Amphion.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os

import torch
from models.tts.metis.metis import Metis


from huggingface_hub import snapshot_download
from utils.util import load_config
import soundfile as sf
import os
from pathlib import Path

def _resolve_or_download_ckpt(local_path, repo_id, allow_patterns, local_dir):
    if os.path.exists(local_path):
        return local_path

    ckpt_dir = snapshot_download(
        repo_id,
        repo_type="model",
        local_dir=local_dir,
        allow_patterns=allow_patterns,
    )
    return os.path.join(ckpt_dir, local_path.replace("./models/tts/metis/ckpt/", ""))

def _download_voicebank_from_huggingface(
    local_dir: str | Path, 
    repo_id: str = "JacobLinCool/VoiceBank-DEMAND-16k",
    allow_patterns: list[str] = ["VoiceBank-DEMAND-16k/*.wav"],
):
    local_dir = Path(local_dir) if isinstance(local_dir, str) else local_dir
    local_dir.mkdir(parents=True, exist_ok=True)

    if any(local_dir.iterdir()):
        return str(local_dir)
    
    snapshot_download(
        repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )

    return str(local_dir)


if __name__ == "__main__":

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # SE
    metis_cfg = load_config("./models/tts/metis/config/se.json")

    # download model checkpoints.

    ########################## lora-based fine-tuned model ##########################

    # download base model, lora weights, and adapter weights
    base_ckpt_path = _resolve_or_download_ckpt(
        "./models/tts/metis/ckpt/metis_base/model.safetensors",
        "amphion/metis",
        allow_patterns=["metis_base/model.safetensors"],
        local_dir="./models/tts/metis/ckpt",
    )
    lora_ckpt_path = _resolve_or_download_ckpt(
        "./models/tts/metis/ckpt/metis_se/metis_se_lora_32.safetensors",
        "amphion/metis",
        allow_patterns=["metis_se/metis_se_lora_32.safetensors"],
        local_dir="./models/tts/metis/ckpt",
    )
    adapter_ckpt_path = _resolve_or_download_ckpt(
        "./models/tts/metis/ckpt/metis_se/metis_se_lora_32_adapter.safetensors",
        "amphion/metis",
        allow_patterns=["metis_se/metis_se_lora_32_adapter.safetensors"],
        local_dir="./models/tts/metis/ckpt",
    )

    metis = Metis(
        base_ckpt_path=base_ckpt_path,
        lora_ckpt_path=lora_ckpt_path,
        adapter_ckpt_path=adapter_ckpt_path,
        cfg=metis_cfg,
        device=device,
        model_type="se",
    )

    ##########################################################################################

    source_speech_path = "./models/tts/metis/wav/se/noise.wav"

    n_timesteps = 10
    cfg = 0.0

    gen_speech = metis(
        source_speech_path=source_speech_path,
        cfg=cfg,
        n_timesteps=n_timesteps,
        model_type="se",
    )

    sf.write("./models/tts/metis/wav/se/gen.wav", gen_speech, 24000)
