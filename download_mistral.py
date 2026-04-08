#!/usr/bin/env python3
"""Download Mistral-7B-v0.1 weights into ./models/Mistral-7B-v0.1 (requires huggingface-cli login if gated)."""
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "mistralai/Mistral-7B-v0.1"
ROOT = Path(__file__).resolve().parent
LOCAL_DIR = ROOT / "models" / "Mistral-7B-v0.1"

def main() -> None:
    LOCAL_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID} -> {LOCAL_DIR}")
    snapshot_download(repo_id=REPO_ID, local_dir=str(LOCAL_DIR))
    print("Done.")

if __name__ == "__main__":
    main()
