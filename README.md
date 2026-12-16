# TinyMind

A small transformer language model in PyTorch. I trained it in stages:
childhood, adolescence, then one field (science, stories or code), to
see how a model changes when the training data gets harder step by
step instead of all at once.

## The idea

One change from a normal transformer: forgetting attention. A token
matters less the further back it is:

```
weight(distance) = exp(-decay * max(0, distance - echoic))
```

`echoic` = recent tokens kept at full weight (default 5).
`decay = 0` is normal attention. Everything else is standard:
embeddings, transformer blocks, output head.

Two sizes in `config.py`: small (2 layers, dim 128, word tokenizer,
trains on CPU in minutes) and large (6 layers, dim 256, BPE
tokenizer, better on GPU).

## Data

Childhood and adolescence are synthetic stories from templates in
`data.py` (2,000 + 1,500). The field data is also templated (600
texts each). The large model also uses 5,000 stories from
TinyStories (`data/tinystories.txt`, see `download_data.py`).

The synthetic data is simple on purpose. It is also very repeated,
so low loss on it mostly means memorisation.

## How to run

```
pip install -r requirements.txt
python data.py
python tokenizer.py
bash run_all.sh
python demo_lifecycle.py
```

Large model: `bash run_large.sh` then `bash run_large_spec.sh`.
`python interface.py` opens a small web page on localhost:8000 to
compare the child, teen and adult checkpoints on the same prompt.
Checkpoints are created in `checkpoints/`, they are not in the repo.

Tests: `pytest tests/ -q` (tokenizers).

## Results

From the logs in `results/` (large model, CPU):

- Childhood on TinyStories: eval loss 3.6833 with forgetting,
  3.6518 without. So forgetting gave no clear benefit at this
  scale, and it was only one run.
- After adolescence training, the model scored 6.3255 on
  TinyStories where the child model scored 3.6833. Training on the
  new stage overwrote the old one.
- Adult models fit their templated field data well and get much
  worse on TinyStories. That is memorisation, not real skill.
- Generation from the child model is often garbled. The teen model
  makes coherent templated sentences.

## Files

- `model.py` - transformer with forgetting attention
- `config.py` - small and large settings
- `data.py`, `download_data.py` - data generation and download
- `tokenizer.py`, `bpe_tokenizer.py` - word and BPE tokenizers
- `train.py`, `specialize.py` - training stages
- `generate.py`, `evaluate.py`, `benchmarks.py` - generation and evaluation
- `experiments.py` - list of ablation experiments
- `demo_lifecycle.py`, `interface.py` - demos
- `results/` - training logs and loss curves
