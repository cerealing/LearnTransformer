import argparse
import csv
import hashlib
import json
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from build_isolated_math import equations, question_key


def operands(prompt):
    return tuple(map(int, re.split(r"[+x/\-]", prompt.removesuffix("="))))


def arithmetic_pattern(family, nums, answer):
    widths = tuple(len(str(n)) for n in nums)
    if family in ("add", "sum3", "multiply"):
        widths = tuple(sorted(widths))
    columns = []
    if family in ("add", "sum3", "subtract"):
        carry = 0
        for column in range(max(widths)):
            digits = [n // 10**column % 10 for n in nums]
            carry = (int(digits[0] < digits[1] + carry) if family == "subtract"
                     else (sum(digits) + carry) // 10)
            columns.append(carry)
    if family == "divide":
        columns.append(int("0" in answer[1:]))
    return family, widths, len(answer), tuple(columns)


def draw(rng, pattern):
    family, widths, answer_width, _ = pattern

    def number(width, minimum=0):
        floor = 0 if width == 1 else 10**(width - 1)
        return rng.randint(max(floor, minimum), 10**width - 1)

    if family == "divide":
        divisor, quotient = number(widths[1], minimum=1), number(answer_width)
        nums = (divisor * quotient, divisor)
    else:
        nums = tuple(number(width) for width in widths)
        if family in ("add", "sum3", "multiply"):
            nums = tuple(rng.sample(nums, len(nums)))
    return nums


def atomic_text(path, value):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(value, encoding="utf-8")
    pending.replace(path)


class AdaptiveMath:
    def __init__(self, directory, tests, test_hash, interval=3600, share=0.35):
        if interval <= 0 or not 0 < share < 1:
            raise ValueError("Adaptive math requires a positive interval and a share between zero and one")
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.tests = {row["prompt"]: row for row in tests}
        self.reserved = {question_key(row["family"], operands(row["prompt"])) for row in tests}
        self.test_hash = test_hash
        self.interval = interval
        self.share = share
        self.latest = directory / "latest.json"
        self.review = None
        self.rows = []
        if self.latest.exists():
            review = json.loads(self.latest.read_text(encoding="utf-8"))
            if review["test_sha256"] != test_hash:
                raise ValueError("Adaptive records use a different fixed evaluation set")
            source = directory / Path(review["file"]).name
            with source.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            self.rows = [(row["prompt"], row["answer"]) for row in rows]
            if len(self.rows) != review["rows"] or any(
                question_key(row["family"], operands(row["prompt"])) in self.reserved for row in rows
            ):
                raise ValueError("Adaptive training data overlaps with the evaluation or has an invalid count")
            self.review = review

    def due(self, now=None):
        now = time.time() if now is None else now
        return self.review is None or now >= self.review["reviewed_unix"] + self.interval

    def refresh(self, report, step, score=None, now=None):
        with report.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        if len(rows) != len(self.tests) or {row["prompt"] for row in rows} != self.tests.keys():
            raise ValueError("The source report does not cover the fixed evaluation")
        incorrect = []
        for row in rows:
            test = self.tests[row["prompt"]]
            if (
                row["family"] != test["family"] or row["answer"] != test["answer"]
                or row["correct"] not in ("True", "False")
            ):
                raise ValueError(f"Invalid evaluation row for {row['prompt']!r}")
            if row["correct"] == "False":
                incorrect.append(row)
        correct = len(rows) - len(incorrect)
        if score is not None and correct != score:
            raise ValueError("The report score differs from the trainer score")
        now = time.time() if now is None else now
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        seed = int(hashlib.sha256(report.read_bytes()).hexdigest()[:16], 16)
        rng = random.Random(seed)
        groups = Counter(arithmetic_pattern(row["family"], operands(row["prompt"]), row["answer"])
                         for row in incorrect)
        seen = set(self.reserved)
        generated = []
        categories = []
        for pattern, weight in sorted(groups.items()):
            family = pattern[0]
            requested = min(1800, max(128, round(8000 * weight / len(incorrect))))
            count = 0
            for _ in range(requested * 18):
                nums = draw(rng, pattern)
                if family == "subtract" and nums[0] < nums[1]:
                    continue
                prompt, answer = equations(family, nums)
                key = question_key(family, nums)
                if key in seen or arithmetic_pattern(family, nums, answer) != pattern:
                    continue
                seen.add(key)
                generated.append({"prompt": prompt, "answer": answer, "family": family})
                count += 1
                if count == requested:
                    break
            categories.append({"family": family, "operand_digits": pattern[1],
                               "answer_digits": pattern[2], "column_pattern": pattern[3],
                               "missed": weight, "generated": count})
        filename = f"step-{step:08d}-{stamp}.jsonl"
        atomic_text(self.directory / filename, "".join(json.dumps(row) + "\n" for row in generated))
        review = {"reviewed_at": datetime.fromtimestamp(now, timezone.utc).isoformat(), "reviewed_unix": now,
                  "interval_seconds": self.interval, "target_share_of_direct_batch": self.share,
                  "test_sha256": self.test_hash, "step": step, "correct": correct, "total": len(rows),
                  "missed_ids": [row["id"] for row in incorrect], "groups": categories,
                  "file": filename, "rows": len(generated), "source_report": str(report)}
        payload = json.dumps(review, indent=2) + "\n"
        atomic_text(self.directory / filename.replace(".jsonl", ".review.json"), payload)
        atomic_text(self.latest, payload)
        self.review = review
        self.rows = [(row["prompt"], row["answer"]) for row in generated]
        print(f"[adaptive math] step {step}: {correct}/{len(rows)}, {len(generated)} practice rows; "
              f"{self.directory / filename}", flush=True)
        return review

    def mix(self, rng, rows):
        count = min(max(1, round(len(rows) * self.share)), len(self.rows))
        selected = rng.choice(len(self.rows), size=count, replace=False)
        positions = rng.choice(len(rows), size=count, replace=False)
        mixed = list(rows)
        for position, index in zip(positions, selected, strict=True):
            mixed[position] = self.rows[index]
        return mixed, count


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--step", type=int, required=True)
    args = cli.parse_args()
    settings = json.loads((args.run / "adaptive-math.json").read_text(encoding="utf-8-sig"))
    gate = json.loads((args.run / "chinese-math-gate.json").read_text(encoding="utf-8-sig"))
    status = json.loads((args.run / "status.json").read_text(encoding="utf-8-sig"))
    test_bytes = Path(status["test_set"]).read_bytes()
    test_hash = hashlib.sha256(test_bytes).hexdigest()
    if test_hash != gate["test_sha256"]:
        raise ValueError("Fixed evaluation hash mismatch")
    tests = [json.loads(row) for row in test_bytes.decode("utf-8-sig").splitlines()]
    adaptive = AdaptiveMath(args.run / "targeted-math", tests, test_hash,
                            interval=settings["interval_seconds"], share=settings["target_share"])
    adaptive.refresh(args.report, args.step)


if __name__ == "__main__":
    main()
