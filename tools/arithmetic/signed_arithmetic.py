import argparse
import hashlib
import json
import random
from itertools import product
from pathlib import Path

import numpy as np


FAMILIES = ("negative_two", "negative_three", "negative_four", "mixed_negative", "mixed_positive")
OPERATORS = {width: [ops for ops in product("+-", repeat=width - 1) if set(ops) == {"+", "-"}]
             for width in (3, 4)}
ROW_DTYPE = np.dtype([("prompt", "S16"), ("answer", "S5")])
TESTS_PER_FAMILY = 20
TWO_ONLY_BATCHES = 20
SUBTRACTION_BATCHES = 50


def make_equation(operands, operators):
    signed = [(1, operands[0]), *((1 if op == "+" else -1, n)
                                   for op, n in zip(operators, operands[1:], strict=True))]
    prompt = str(operands[0]) + "".join(f"{op}{n}" for op, n in zip(operators, operands[1:], strict=True)) + "="
    return prompt, sum(sign * n for sign, n in signed), tuple(sorted(signed))


def number(rng):
    return rng.randrange(rng.choice((10, 100, 100, 1000)))


def draw(rng, family, mixed_width=None):
    if family == "negative_three":
        return make_equation([number(rng) for _ in range(3)], "--")
    if family == "negative_four":
        return make_equation([number(rng) for _ in range(4)], "---")
    width = mixed_width or rng.choice((3, 4))
    return make_equation([number(rng) for _ in range(width)], rng.choice(OPERATORS[width]))


def unique_examples(rng, family, size, seen, width=None):
    for _ in range(size):
        while True:
            prompt, answer, key = draw(rng, family, width)
            sign_matches = answer > 0 if family == "mixed_positive" else answer < 0
            if sign_matches and key not in seen:
                seen.add(key)
                yield prompt, str(answer)
                break


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build(output, seed, per_complex_family):
    rng = random.Random(seed)
    rows_two = [(f"{a}-{b}=", str(a - b)) for b in range(1, 100) for a in range(b)]
    very_easy = [row for row in rows_two if len(row[0]) == 4]
    other_two = [row for row in rows_two if len(row[0]) != 4]
    holdout_two = set(rng.sample(very_easy, TESTS_PER_FAMILY // 2) +
                      rng.sample(other_two, TESTS_PER_FAMILY // 2))
    train_two = [row for row in rows_two if row not in holdout_two]
    two_easy_rows = len(very_easy) - TESTS_PER_FAMILY // 2
    seen = set()
    test_by_family = {FAMILIES[0]: sorted(holdout_two)}
    for family in FAMILIES[1:]:
        if family.startswith("mixed_"):
            test_by_family[family] = [row for width in (3, 4)
                                      for row in unique_examples(rng, family, TESTS_PER_FAMILY // 2, seen, width)]
        else:
            test_by_family[family] = list(unique_examples(rng, family, TESTS_PER_FAMILY, seen))

    output.mkdir()
    tests = []
    ranges = {}
    train_rows = []
    for family in FAMILIES:
        examples = train_two if family == FAMILIES[0] else list(unique_examples(rng, family, per_complex_family, seen))
        start = len(train_rows)
        train_rows.extend(examples)
        ranges[family] = [start, len(train_rows)]
        write_rows(output / f"{family}.jsonl", ({"prompt": p, "answer": a} for p, a in examples))
        for prompt, answer in test_by_family[family]:
            tests.append({"id": len(tests) + 1, "family": family, "prompt": prompt, "answer": answer})
    if any(len(p) > 16 or len(a) > 5 for p, a in train_rows):
        raise ValueError("A generated equation exceeds the tokenizer limits")
    np.save(output / "train.npy", np.asarray(train_rows, dtype=ROW_DTYPE), allow_pickle=False)
    exam = output / "test-100.jsonl"
    write_rows(exam, tests)
    info = {"rows": len(train_rows), "ranges": ranges, "two_easy_rows": two_easy_rows, "test_rows": len(tests),
            "test_sha256": hashlib.sha256(exam.read_bytes()).hexdigest(), "seed": seed}
    ready = output / "READY.json.part"
    ready.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    ready.replace(output / "READY.json")
    print(json.dumps(info), flush=True)


class SignedArithmetic:
    def __init__(self, root, share):
        if isinstance(share, bool) or not 0 < share < 1:
            raise ValueError("Signed arithmetic share must leave space for ordinary arithmetic")
        self.root = root
        self.share = share
        self.info = json.loads((root / "READY.json").read_bytes())
        self.rows = np.load(root / "train.npy", mmap_mode="r", allow_pickle=False)
        self.ranges = self.info["ranges"]
        next_start = 0
        for family in FAMILIES:
            start, end = self.ranges[family]
            if start != next_start or not start < end:
                raise ValueError("Invalid signed arithmetic family ranges")
            next_start = end
        if (self.rows.dtype != ROW_DTYPE or self.rows.shape != (self.info["rows"],)
                or next_start != len(self.rows) or not 0 < self.info["two_easy_rows"] < self.ranges[FAMILIES[0]][1]):
            raise ValueError("Signed arithmetic rows do not match their metadata")
        raw = (root / "test-100.jsonl").read_bytes()
        self.tests = [json.loads(line) for line in raw.splitlines()]
        if (hashlib.sha256(raw).hexdigest() != self.info["test_sha256"]
                or len(self.tests) != self.info["test_rows"]
                or len({row["prompt"] for row in self.tests}) != len(self.tests)):
            raise ValueError("Invalid signed arithmetic evaluation set")

    @staticmethod
    def phase(updates):
        if updates < TWO_ONLY_BATCHES:
            return "two_numbers"
        if updates < SUBTRACTION_BATCHES:
            return "multi_number_subtraction"
        return "mixed_add_subtract"

    def mix(self, rng, rows, updates):
        count = min(max(1, round(len(rows) * self.share)), len(rows) - 1)
        phase = self.phase(updates)
        if phase == "two_numbers":
            order = (FAMILIES[0],)
            offset = 0
        elif phase == "multi_number_subtraction":
            order = (FAMILIES[0], FAMILIES[1], FAMILIES[2], FAMILIES[0], FAMILIES[1])
            offset = updates * count
        else:
            order = FAMILIES
            offset = updates * count
        added = []
        combined = list(rows)
        for i, pos in enumerate(rng.choice(len(rows), size=count, replace=False)):
            family = order[(offset + i) % len(order)]
            start, end = self.ranges[family]
            if family == FAMILIES[0] and rng.integers(2):
                end = self.info["two_easy_rows"]
            prompt, answer = self.rows[rng.integers(start, end)]
            combined[pos] = (prompt.decode("ascii"), answer.decode("ascii"))
            added.append(family)
        return combined, added


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=20261206)
    cli.add_argument("--per-complex-family", type=int, default=25000)
    args = cli.parse_args()
    if args.per_complex_family < 1:
        cli.error("Use a positive number of training rows")
    build(args.output, args.seed, args.per_complex_family)
