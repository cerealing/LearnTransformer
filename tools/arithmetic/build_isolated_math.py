import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np


FAMILIES = ("add", "subtract", "multiply", "divide", "sum3")
EASY_FAMILIES = ("copy", "add", "subtract", "multiply", "divide", "sum3")
SYMBOLS = {"add": "+", "subtract": "-", "multiply": "x", "divide": "/", "sum3": "+"}
ANCHORS = {
    0: ("copy", (1,)), 1: ("copy", (555,)), 2: ("add", (1, 1)),
    10: ("add", (2, 3)), 11: ("sum3", (1, 1, 1)),
}


def question_key(family, operands):
    if family in {"add", "multiply", "sum3"}:
        operands = tuple(sorted(operands))
    return family, operands


def equations(family, operands):
    if family == "copy":
        return str(operands[0]) + "=", str(operands[0])
    a, b = operands[:2]
    if family in {"add", "sum3"}:
        answer = sum(operands)
    elif family == "subtract":
        answer = a - b
    elif family == "multiply":
        answer = a * b
    else:
        answer, remainder = divmod(a, b)
        if remainder:
            raise ValueError(f"Non-integral division: {a}/{b}")
    return SYMBOLS[family].join(map(str, operands)) + "=", str(answer)


def draw_operands(rng, family, easy):
    if family == "copy":
        form = rng.randrange(4)
        if form == 0:
            return (rng.randrange(10),)
        if form == 1:
            return (rng.randrange(1, 10) * rng.choice((11, 111, 1111)),)
        return (rng.randrange(10, 1000),)
    if family == "sum3":
        lo, hi = (0, 9) if easy else (10, 99)
        return tuple(rng.randint(lo, hi) for _ in range(3))
    if easy:
        a, b = rng.randrange(10), rng.randrange(10)
    else:
        ceiling = 99 if rng.randrange(3) else 999
        a, b = rng.randint(10, ceiling), rng.randint(10, ceiling)
    if family == "subtract":
        return (max(a, b), min(a, b))
    if family == "multiply" and not easy:
        return (a, rng.randint(2, 12))
    if family == "divide":
        quotient = a if easy else rng.randint(10, 199)
        divisor = rng.randint(1, 9) if easy else rng.randint(2, 19)
        return (quotient * divisor, divisor)
    return a, b


def make_test(seed):
    rng = random.Random(seed)
    reserved = {question_key(family, operands) for family, operands in ANCHORS.values()}
    picked = set()
    cases = []
    for easy, plan in ((True, (5, 5, 4, 5, 5, 6)), (False, (14,) * 5)):
        for family, count in zip(EASY_FAMILIES if easy else FAMILIES, plan):
            for _ in range(count):
                while True:
                    operands = draw_operands(rng, family, easy)
                    key = question_key(family, operands)
                    if key not in picked and key not in reserved:
                        picked.add(key)
                        break
                prompt, answer = equations(family, operands)
                cases.append({"family": family, "difficulty": "easy" if easy else "standard",
                              "prompt": prompt, "answer": answer})
    rng.shuffle(cases)
    return [{"id": i, **case} for i, case in enumerate(cases, 1)], picked


def build(output, target_bytes, seed):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "READY.json").exists():
        raise FileExistsError(f"Data already prepared at {output}")
    cases, held_out = make_test(seed + 1)
    rng = random.Random(seed)
    text_stage = output / "equations.txt.part"
    index_stage = output / "equations.offsets.part"
    easy_mix = ("copy", "copy", "add", "add", "add", "subtract", "subtract",
                "multiply", "multiply", "divide", "sum3")
    digest = hashlib.sha256()
    counts = Counter()
    byte_count = line_count = 0
    report_at = max(1, target_bytes // 10)
    with text_stage.open("wb", buffering=1024**2) as text, index_stage.open("wb", buffering=1024**2) as index:
        np.array([0], dtype="<u4").tofile(index)
        while byte_count < target_bytes:
            rows = []
            families = []
            for offset in range(25_000):
                easy = offset % 10 < 3
                anchor = ANCHORS.get(line_count + offset)
                if anchor is not None:
                    family, operands = anchor
                else:
                    family = rng.choice(easy_mix if easy else FAMILIES)
                    operands = draw_operands(rng, family, easy)
                    while question_key(family, operands) in held_out:
                        operands = draw_operands(rng, family, easy)
                prompt, answer = equations(family, operands)
                rows.append((prompt + answer + "\n").encode("ascii"))
                families.append(("easy" if easy else "standard", family))
            ends = np.cumsum([len(row) for row in rows], dtype=np.uint64)
            if byte_count + int(ends[-1]) >= target_bytes:
                keep = 10 * (int(np.searchsorted(ends[9::10], target_bytes - byte_count)) + 1)
                rows, families, ends = rows[:keep], families[:keep], ends[:keep]
            payload = b"".join(rows)
            text.write(payload)
            (ends + byte_count).astype("<u4").tofile(index)
            digest.update(payload)
            counts.update(families)
            byte_count += len(payload)
            line_count += len(rows)
            if byte_count >= report_at:
                print(f"{byte_count:,} bytes; {line_count:,} equations", flush=True)
                report_at = byte_count + max(1, target_bytes // 10)
    text_stage.replace(output / "equations.txt")
    index_stage.replace(output / "equations.offsets")
    test_file = output / "test-100.jsonl"
    test_file.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    breakdown = {bucket: {family: n for (b, family), n in counts.items() if b == bucket}
                 for bucket in ("easy", "standard")}
    assert sum(breakdown["easy"].values()) * 10 == line_count * 3
    metadata = {"bytes": byte_count, "equations": line_count, "easy_fraction": 0.30,
                "counts": breakdown, "seed": seed, "data_sha256": digest.hexdigest(),
                "test_sha256": hashlib.sha256(test_file.read_bytes()).hexdigest(),
                "test_rows": len(cases), "index": "little-endian uint32, N+1 offsets"}
    temp = output / "READY.json.part"
    temp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temp.replace(output / "READY.json")
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--bytes", type=int, default=1_000_000_000)
    parser.add_argument("--seed", type=int, default=2026120214)
    args = parser.parse_args()
    if not 0 < args.bytes < 4_294_900_000:
        parser.error("unsupported data file size")
    build(args.output, args.bytes, args.seed)


if __name__ == "__main__":
    main()
