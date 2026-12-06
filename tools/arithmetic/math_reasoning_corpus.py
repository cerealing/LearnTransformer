import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F


def weighted_causal_loss(logits, labels, weights):
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                             labels[:, 1:].reshape(-1), ignore_index=-100, reduction="none")
    weights = weights[:, 1:].reshape(-1)
    return (losses * weights).sum() / weights.sum()


class MathReasoningCorpus:
    def __init__(self, root, tokenizer_path, test_hash, key_steps_root=None):
        source_ready = (root / "READY.json").read_bytes()
        metadata = json.loads(source_ready)
        if metadata["tokenizer_sha256"] != hashlib.sha256(tokenizer_path.read_bytes()).hexdigest():
            raise ValueError("The reasoning corpus uses a different tokenizer")
        if metadata["test_sha256"] != test_hash:
            raise ValueError("The reasoning corpus was prepared against a different evaluation set")
        self.tokens = np.load(root / "tokens.npy", mmap_mode="r", allow_pickle=False)
        self.spans = np.load(root / "spans.npy", mmap_mode="r", allow_pickle=False)
        self.division_rows = metadata["families"]["division"]
        total_rows = metadata["rows"]
        if (metadata["row_order"] != ["division", "multi_add"]
                or total_rows != self.division_rows + metadata["families"]["multi_add"]
                or not 0 < self.division_rows < total_rows
                or self.tokens.shape != (total_rows, metadata["max_tokens"])):
            raise ValueError("Reasoning corpus arrays do not match their metadata")
        self._check_spans(self.tokens, self.spans, metadata["eos_token_id"])
        self.max_width = self.tokens.shape[1]
        self.scratchpad_markers = metadata.get("scratchpad_markers")
        self.division_format = metadata.get("division_format")
        if key_steps_root is not None:
            self.key_steps = json.loads((key_steps_root / "READY.json").read_bytes())
            if (self.key_steps["source_ready_sha256"] != hashlib.sha256(source_ready).hexdigest()
                    or self.key_steps["test_sha256"] != test_hash
                    or self.key_steps["holdout_sha256"] != metadata["holdout_sha256"]):
                raise ValueError("Key-step weights were built for a different reasoning corpus")
            self.full_weights = np.load(key_steps_root / "full.weights.npy", mmap_mode="r", allow_pickle=False)
            self.short_tokens = np.load(key_steps_root / "short.tokens.npy", mmap_mode="r", allow_pickle=False)
            self.short_spans = np.load(key_steps_root / "short.spans.npy", mmap_mode="r", allow_pickle=False)
            self.short_weights = np.load(key_steps_root / "short.weights.npy", mmap_mode="r", allow_pickle=False)
            families = self.key_steps["short_families"]
            self.short_division_rows = families["division"]
            self.short_bring_down_rows = self.key_steps.get("short_division_bring_down_rows", 0)
            if (min(families["division"], families["multi_add"]) < 1
                    or type(self.short_bring_down_rows) is not int
                    or not 0 <= self.short_bring_down_rows < self.short_division_rows
                    or self.short_tokens.shape != (families["division"] + families["multi_add"],
                                                   self.key_steps["short_max_tokens"])
                    or self.full_weights.shape != self.tokens.shape or self.full_weights.dtype != np.uint8
                    or self.short_weights.shape != self.short_tokens.shape or self.short_weights.dtype != np.uint8):
                raise ValueError("Key-step corpus arrays do not match their metadata")
            self._check_spans(self.short_tokens, self.short_spans, metadata["eos_token_id"])

    @staticmethod
    def _check_spans(tokens, spans, eos):
        if spans.shape != (len(tokens), 2):
            raise ValueError("Reasoning corpus has invalid solution spans")
        start, end = spans.T.astype(np.int64)
        if (np.any(start < 1) or np.any(end <= start + 1) or np.any(end > tokens.shape[1])
                or np.any(tokens[np.arange(len(tokens)), end - 1] != eos)):
            raise ValueError("Reasoning corpus has invalid solution spans")

    def batch(self, rng, device):
        inputs, labels, _, count, supervised = self._batch(rng, device, self.tokens, self.spans, self.division_rows)
        return inputs, labels, count, supervised

    def key_step_batch(self, rng, device, short=False):
        if short:
            division_range = None
            if self.short_bring_down_rows:
                split = self.short_division_rows - self.short_bring_down_rows
                division_range = (split, self.short_division_rows) if rng.integers(2) else (0, split)
            return self._batch(rng, device, self.short_tokens, self.short_spans, self.short_division_rows,
                               self.short_weights, division_range)
        return self._batch(rng, device, self.tokens, self.spans, self.division_rows, self.full_weights)

    @staticmethod
    def _batch(rng, device, tokens, spans, division_rows, weights=None, division_range=None):
        left, right = division_range or (0, division_rows)
        rows = [rng.integers(left, right), rng.integers(division_rows, len(tokens))]
        spans = spans[rows].astype(np.int64)
        width = int(spans[:, 1].max())
        inputs = tokens[rows, :width].astype(np.int64)
        positions = np.arange(width)[None, :]
        active = (positions >= spans[:, 0, None]) & (positions < spans[:, 1, None])
        labels = np.where(active, inputs, -100)
        loss_weights = None if weights is None else torch.as_tensor(weights[rows, :width], device=device)
        return (torch.as_tensor(inputs, device=device), torch.as_tensor(labels, device=device),
                loss_weights, int(spans[:, 1].sum()), int((spans[:, 1] - spans[:, 0]).sum()))
