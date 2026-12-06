import hashlib
import json

import numpy as np
import torch


class ChineseArithmeticCorpus:
    def __init__(self, root, tokenizer_path):
        metadata = json.loads((root / "READY.json").read_text(encoding="utf-8"))
        if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != metadata["tokenizer_sha256"]:
            raise ValueError("Chinese arithmetic token IDs require the corpus tokenizer")
        self.tokens = np.load(root / "train.tokens.npy", mmap_mode="r", allow_pickle=False)
        self.lengths = np.load(root / "train.lengths.npy", mmap_mode="r", allow_pickle=False)
        self.arithmetic_rows = metadata["arithmetic_rows"]
        self.total_rows = metadata["rows"]
        self.pad = metadata["padding_token_id"]
        self.max_answer_tokens = metadata["max_answer_tokens"]
        if (self.tokens.shape != (self.total_rows, metadata["token_width"])
                or self.lengths.shape != (self.total_rows, 2)
                or not 0 < self.arithmetic_rows < self.total_rows
                or self.total_rows - self.arithmetic_rows != metadata["intro_translation_rows"]):
            raise ValueError("Chinese arithmetic arrays disagree with their metadata")

    @staticmethod
    def intro_count(size):
        if size <= 0 or size % 5:
            raise ValueError("The Chinese arithmetic batch size must be divisible by five")
        return size // 5

    def sample_indices(self, rng, size):
        intro = self.intro_count(size)
        arithmetic_rows = rng.integers(self.arithmetic_rows, size=size - intro)
        intro_rows = rng.integers(self.arithmetic_rows, self.total_rows, size=intro)
        return rng.permutation(np.concatenate((arithmetic_rows, intro_rows)))

    def batch(self, rng, size, answer_slots, device):
        if answer_slots < self.max_answer_tokens:
            raise ValueError("The Chinese arithmetic answer exceeds the generation limit")
        indices = self.sample_indices(rng, size)
        rows = self.tokens[indices]
        spans = self.lengths[indices]
        prompt_width = int(spans[:, 0].max())
        inputs = np.full((size, prompt_width), self.pad, dtype=np.int64)
        mask = np.zeros((size, prompt_width), dtype=np.bool_)
        targets = np.full((size, answer_slots), -100, dtype=np.int64)
        for i, (prompt, answer) in enumerate(spans.tolist()):
            inputs[i, -prompt:] = rows[i, :prompt]
            mask[i, -prompt:] = True
            targets[i, :answer] = rows[i, prompt:prompt + answer]
        return (torch.as_tensor(inputs, device=device), torch.as_tensor(mask, device=device),
                torch.as_tensor(targets, device=device), int(spans.sum()))
