#!/bin/bash
set -x
python3 specialize.py --field code --base checkpoints/large_teen.pt --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 1 --steps_per_epoch 100 --out checkpoints/large_adult_code.pt
python3 specialize.py --field science --base checkpoints/large_teen.pt --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 1 --steps_per_epoch 100 --out checkpoints/large_adult_science.pt
python3 specialize.py --field stories --base checkpoints/large_teen.pt --config large --tokenizer bpe --vocab bpe_vocab.json --epochs 1 --steps_per_epoch 100 --out checkpoints/large_adult_stories.pt
echo "=== LARGE SPECIALIZATION DONE ==="
ls -lh checkpoints/large_adult_*.pt
