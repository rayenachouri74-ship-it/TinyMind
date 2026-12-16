"""
Download TinyStories data, with synthetic data as fallback.

The large model is trained on 5,000 stories from TinyStories
(roneneldan/TinyStories on HuggingFace). This script downloads a
subset and writes it to data/tinystories.txt. If the download
fails, the synthetic data from data.py can be used instead.
"""
import subprocess
import sys


def main():
    print("Trying TinyStories download via HuggingFace datasets...")
    print("This needs internet and the datasets library.")
    print("Fallback: python data.py  (synthetic, for testing only)")
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train[:10000]")
        print(f"Downloaded TinyStories subset: {len(ds)} stories")
        with open("data/tinystories.txt", "w") as f:
            for ex in ds:
                text = ex.get("text", "").replace("\n", " ").strip()
                if text:
                    f.write(text + "\n")
        print("Saved: data/tinystories.txt")
    except Exception as e:
        print(f"Download failed: {e}")
        print("Fallback: run 'python data.py' to build synthetic data.")


if __name__ == "__main__":
    main()
