"""
Model and training settings.

Two sizes:
  small: 2 layers, dim 128, 4 heads, context 64, word tokenizer.
         Trains quickly on CPU.
  large: 6 layers, dim 256, 8 heads, context 128, BPE tokenizer.
         Slower, better run on GPU.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # Model
    n_layer: int = 6
    n_embd: int = 256
    n_head: int = 8
    block_size: int = 128
    vocab_size: int = 8000  # overridden by tokenizer vocab size at runtime
    dropout: float = 0.0
    # Forgetting
    decay: float = 0.02
    echoic: int = 5
    # Training
    batch_size: int = 64
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    max_steps: int = 5000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    # Life cycle
    childhood_epochs: int = 3
    adolescence_epochs: int = 3
    adult_epochs: int = 2


SMALL = Config(
    n_layer=2, n_embd=128, n_head=4, block_size=64,
    vocab_size=5000, max_steps=600,
)

LARGE = Config()  # defaults above


def get_config(name="large"):
    return SMALL if name == "small" else LARGE
