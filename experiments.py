"""
Ablation experiments for the forgetting attention.

Each experiment changes one setting at a time:
  E1  decay=0.00, echoic=5, curriculum=off  (normal attention)
  E2  decay=0.02, echoic=5, curriculum=off
  E3  decay=0.05, echoic=5, curriculum=off
  E4  decay=0.02, echoic=0, curriculum=off
  E5  decay=0.02, echoic=5, curriculum=on   (childhood, then adolescence)
  E6  E5 plus adult specialization in one field

This script only prints the training commands for each experiment.
It does not train anything itself.
"""
import itertools

EXPERIMENTS = [
    ("E1_base", {"decay": 0.0, "echoic": 5, "curriculum": False}),
    ("E2_forgetting", {"decay": 0.02, "echoic": 5, "curriculum": False}),
    ("E3_strong_forgetting", {"decay": 0.05, "echoic": 5, "curriculum": False}),
    ("E4_no_echoic", {"decay": 0.02, "echoic": 0, "curriculum": False}),
    ("E5_lifecycle", {"decay": 0.02, "echoic": 5, "curriculum": True}),
    ("E6_full_adult", {"decay": 0.02, "echoic": 5, "curriculum": True}),
]


def main():
    print("TinyMind experiments:")
    print()
    for name, cfg in EXPERIMENTS:
        print(f"{name}: decay={cfg['decay']} echoic={cfg['echoic']} curriculum={cfg['curriculum']}")
        print(f"  python train.py --stage childhood --epochs 3 --decay {cfg['decay']} --echoic {cfg['echoic']} --out checkpoints/{name}_child.pt")
        if cfg["curriculum"]:
            print(f"  python train.py --stage adolescence --init checkpoints/{name}_child.pt --epochs 3 --decay {cfg['decay']} --out checkpoints/{name}_teen.pt")
            print(f"  python benchmarks.py --checkpoint checkpoints/{name}_teen.pt --decay {cfg['decay']}")
        print()
    print("Results table:")
    print("| Exp | Decay | Echoic | Curriculum | Loss | Grammar % | Notes |")
    print("|-----|-------|--------|------------|------|-----------|-------|")


if __name__ == "__main__":
    main()
