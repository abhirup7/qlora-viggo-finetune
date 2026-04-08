# QLoRA ViGGO fine-tune (Mistral 7B)

## What is ViGGO?

**ViGGO** is a data-to-text dataset in the **video games** domain (part of the **GEM** benchmark on Hugging Face: `gem/viggo`). Each example has:

- A **target sentence**: natural language about games (often from a dialogue).
- A **meaning representation (MR)**: a structured function call–style string (intent + slots like game name, genre, platform, etc.).

The **training set** teaches the model to map **language → MR** (or the reverse, depending on prompt design). In this notebook the prompt asks: given the **target sentence**, produce the **meaning representation** — so the model learns ViGGO’s schema (allowed intents and attribute names).

## “GEM” vs Google **Gemma**

- **`gem/viggo`** = dataset name on the Hub (GEM benchmark).
- **Gemma** = Google’s model family; unrelated to ViGGO.

**Gemma tokenizer:** Google’s Gemma checkpoints ship with a **SentencePiece**-based tokenizer. In Hugging Face you load it with the **same repo as the model**, e.g. `AutoTokenizer.from_pretrained("google/gemma-2-2b")`. You **cannot** reuse a Mistral tokenizer for Gemma (different vocabulary and rules).

## Setup (already done on your machine)

```bash
conda activate qlora-viggo
cd /Users/abhirup7/qlora-viggo-finetune
jupyter notebook  # or: jupyter lab
```

Select the kernel **Python (qlora-viggo)**.

- **Weights:** `models/Mistral-7B-v0.1/` (~14 GB). Re-download with:
  `python download_mistral.py`
- **M3 Mac:** `local_config.py` loads **fp16 on MPS** (no CUDA 4-bit). Training uses `adamw_torch` instead of `paged_adamw_8bit`. For full **QLoRA 4-bit**, use a **Linux + NVIDIA GPU**.

## Environment

Created from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate qlora-viggo
```
