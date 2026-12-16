#!/bin/bash
set -x
echo "=== LARGE CHILDHOOD ===" 
python3 train.py --stage tinystories --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 2 --steps_per_epoch 150 --batch_size 16 --decay 0.02 --out checkpoints/large_child.pt
echo "=== LARGE ADOLESCENCE ==="
python3 train.py --stage adolescence --config large --tokenizer bpe --vocab bpe_vocab.json --init checkpoints/large_child.pt --epochs 2 --steps_per_epoch 150 --batch_size 16 --decay 0.02 --out checkpoints/large_teen.pt
echo "=== LARGE BASE ==="
python3 train.py --stage tinystories --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 2 --steps_per_epoch 150 --batch_size 16 --decay 0.0 --out checkpoints/large_child_base.pt
echo "=== LARGE SPECIALIZATION ==="
python3 specialize.py --field code --base checkpoints/large_teen.pt --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 1 --steps_per_epoch 100 --out checkpoints/large_adult_code.pt
python3 specialize.py --field science --base checkpoints/large_teen.pt --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 1 --steps_per_epoch 100 --out checkpoints/large_adult_science.pt
python3 specialize.py --field stories --base checkpoints/large_teen.pt --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 1 --steps_per_epoch 100 --out checkpoints/large_adult_stories.pt
echo "=== LARGE TRAINING DONE ==="
ls -lh checkpoints/large_*.pt
