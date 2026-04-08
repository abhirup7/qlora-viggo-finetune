"""
Paths and device helpers for the QLoRA ViGGO notebook (run Jupyter from this folder).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

PROJECT_ROOT = Path(
    os.environ.get("QLORA_PROJECT_ROOT", Path(__file__).resolve().parent)
).resolve()
MODEL_PATH = str(PROJECT_ROOT / "models" / "Mistral-7B-v0.1")
OUTPUT_RUN_DIR = PROJECT_ROOT / "mistral-viggo-finetune"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_model_causal_qlora_first():
    """
    CUDA: 4-bit QLoRA-style load. Apple Silicon / CPU: full fp16/fp32 (bitsandbytes 4-bit
    is not reliably available on macOS; fp16 needs enough unified RAM — ~16 GB+ for 7B).
    """
    device = get_device()
    if device == "cuda":
        return AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            quantization_config=bnb_config(),
            device_map="auto",
        )
    dtype = torch.float16 if device != "cpu" else torch.float32
    return AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=dtype,
        device_map={"": device},
    )
