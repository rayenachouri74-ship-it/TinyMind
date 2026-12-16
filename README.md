# TinyMind

A small transformer language model in PyTorch, trained in stages:
childhood, adolescence, then adulthood in one field (science, stories
or code). The idea is to see how a model changes when the training
data gets harder step by step, instead of training on everything at
once.

## Forgetting attention

The one change from a normal transformer is in the attention. A token
matters less the further back it is:

```
weight(distance) = exp(-decay * max(0, distance - echoic))
```

`echoic` is the number of recent tokens kept at full weight (default
5). `decay = 0` is normal attention, `decay = 0.02` is a mild
forgetting. The rest is standard: token and position embeddings,
transformer blocks with LayerNorm and residual connections, and an
output head.

## Model sizes

Two configs in `config.py`:

| Config | Layers | Dim | Heads | Context | Tokenizer |
|--------|--------|-----|-------|---------|-----------|
| small  | 2      | 128 | 4     | 64      | word (vocab 140) |
| large  | 6      | 256 | 8     | 128     | BPE (vocab 1027) |

The small model trains on CPU in minutes. The large one is slower and
better on GPU.

## Data

- `data/childhood.txt` - 2,000 short synthetic stories from templates
  in `data.py`
- `data/adolescence.txt` - 1,500 longer synthetic stories, same
  templates with because / when / although
- `data/field_science.txt`, `data/field_stories.txt`,
  `data/field_code.txt` - 600 templated texts each for the adult stage
- `data/tinystories.txt` - 5,000 stories from TinyStories, used for
  the large model (see `download_data.py`)

The synthetic data is simple on purpose, so it is easy to see what the
model can and cannot learn from it. The field data is heavily
repeated (the code field has only 4 different snippets), so low loss
there mostly means memorisation.

## How to run

Install:

```
pip install -r requirements.txt
```

Small model, all stages:

```
python data.py
python tokenizer.py
bash run_all.sh
python demo_lifecycle.py
```

Large model (needs `data/tinystories.txt` and `bpe_vocab.json`):

```
bash run_large.sh
bash run_large_spec.sh
```

Other scripts:

```
python train.py --stage childhood --epochs 3 --out checkpoints/child.pt
python generate.py --checkpoint checkpoints/child.pt --prompt "Sam has a"
python evaluate.py --checkpoint checkpoints/teen.pt --stage adolescence
python benchmarks.py --checkpoint checkpoints/teen.pt
python experiments.py
python interface.py
```

`interface.py` starts a small web page at http://localhost:8000 to
compare the child, teen and adult checkpoints on the same prompt.
Checkpoints are not in this repo; they are created by the training
scripts in `checkpoints/`.

## Results

From the logs in `results/` (large model, CPU):

| Stage | Training loss | Eval loss |
|-------|---------------|-----------|
| Childhood, TinyStories, decay 0.02 | 4.9378 -> 3.8729 | 3.6833 |
| Childhood, TinyStories, decay 0 (baseline) | 4.7343 -> 3.7973 | 3.6518 |
| Adolescence, templated data | 0.2451 -> 0.0664 | 0.0637 |
| Teen evaluated on TinyStories | - | 6.3255 |
| Adult code / science / stories, own field | 0.0836 / 0.4816 / 0.3912 | 0.0169 / 0.0625 / 0.0561 |
| Adult code / science / stories, on TinyStories | - | 6.8930 / 7.0287 / 6.3726 |

What this shows, honestly:

- Forgetting attention gave no clear benefit at this scale. The
  baseline without forgetting was slightly better (3.6518 vs 3.6833),
  and it was a single run, so the difference may be noise.
- Training on adolescence overwrote childhood. The teen model scores
  6.3255 on TinyStories where the child model scored 3.6833. No
  rehearsal data was used, so this is expected, but it is strong.
- Adult specialists fit their templated field data well and get much
  worse on TinyStories. That is mostly memorisation of repeated text,
  not real skill in the field.
- Generation from the child model is often garbled. The teen and
  stories models produce coherent templated sentences, for example
  "when sam went to the park the bird followed because it wanted to
  play although it was late and the sky was ...".

Loss curves for the small model are in `results/loss_*.csv`.

## Project structure

```
model.py            transformer with forgetting attention
config.py           small and large model settings
data.py             synthetic data generation and loading
tokenizer.py        word tokenizer
bpe_tokenizer.py    BPE tokenizer
tokenizer_loader.py loads either tokenizer with the same interface
train.py            train one stage
specialize.py       adult stage: choose a field, fine-tune on it
generate.py         generate text from a checkpoint
evaluate.py         loss on one stage, plus a memory test
benchmarks.py       grammar minimal pairs and held-out loss
experiments.py      ablation experiment list (decay / echoic / curriculum)
demo_lifecycle.py   same prompt at child, teen and adult stages
interface.py        web interface for the checkpoints
download_data.py    download TinyStories, synthetic fallback
run_all.sh          train all stages, small config
run_large.sh        train childhood, adolescence, baseline, adults
run_large_spec.sh   adult specialization only
tests/              tokenizer tests
results/            training and evaluation logs, loss curves
```

## Tests

```
pip install pytest
pytest tests/ -q
```

The tests cover the word tokenizer (round trip, unknown words, save
and load) and the BPE tokenizer (round trip).
