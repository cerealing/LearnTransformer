import json
from pathlib import Path

import numpy as np
import torch

from meteor import amp_ctx


class NovelCorpus:
    def __init__(self, root, tokenizer_path, block_size):
        root = Path(root)
        data = root / "data"
        if (data / "tokenizer/tokenizer.json").read_bytes() != tokenizer_path.read_bytes():
            raise ValueError("The novel data and the checkpoint use different tokenizers")
        metadata = json.loads((data / "counts.json").read_text(encoding="utf-8"))
        self.width = block_size
        self.streams = {
            "original_novel": np.memmap(data / "train_original_novel.bin", dtype="<u2", mode="r"),
            "other_novels": np.memmap(data / "train.bin", dtype="<u2", mode="r"),
        }
        for source, key in (("original_novel", "original"), ("other_novels", "novels")):
            if len(self.streams[source]) != metadata["pretrain"][key]["train_tokens"]:
                raise ValueError(f"Unexpected number of training tokens in {source}")
        val_dir = data / "math-answer-only"
        validation_width = metadata["block"]
        val_tokens = np.memmap(val_dir / "val.bin", dtype="<u2", mode="r").reshape(-1, validation_width)
        val_mask = np.memmap(val_dir / "val.mask", dtype="u1", mode="r").reshape(val_tokens.shape)
        novel_rows = np.flatnonzero(val_mask.all(axis=1))
        if len(novel_rows) < 32 or block_size > validation_width:
            raise ValueError("Expected 32 held-out novel blocks within the training context length")
        subset = np.linspace(0, len(novel_rows) - 1, 32, dtype=int)
        self.validation = np.asarray(val_tokens[novel_rows[subset], :block_size], dtype=np.int64)

    def batch(self, source, rng, device):
        corpus = self.streams[source]
        begin = int(rng.integers(0, len(corpus) - self.width + 1))
        return torch.from_numpy(np.array(corpus[begin:begin + self.width], dtype=np.int64))[None].to(device)

    @torch.no_grad()
    def validation_loss(self, model, device):
        model.eval()
        total = 0.0
        with amp_ctx(device, cache_enabled=False):
            for array in self.validation:
                batch = torch.from_numpy(array)[None].to(device)
                total += model(batch, labels=batch)[1].item()
        model.train()
        return total / len(self.validation)
