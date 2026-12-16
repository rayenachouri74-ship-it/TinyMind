"""Load a word or BPE tokenizer with the same interface.

The small model uses word tokens (vocab.json). The large model uses
BPE (bpe_vocab.json). The BPE vocab has no <pad> token, so the
wrapper maps <pad> to id 0 for padding batches.
"""
from tokenizer import WordTokenizer
from bpe_tokenizer import BPETokenizer


class BPEWrapper:
    def __init__(self, tok):
        self._tok = tok
        self.word_to_id = {"<pad>": 0}

    @property
    def vocab_size(self):
        return self._tok.vocab_size

    def encode(self, text, add_bos_eos=False):
        return self._tok.encode(text)

    def decode(self, ids):
        return self._tok.decode(ids)


def load_tokenizer(kind, path):
    if kind == "bpe":
        return BPEWrapper(BPETokenizer.load(path))
    return WordTokenizer.load(path)
