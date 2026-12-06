import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_isolated_math import draw_operands, equations, question_key
from meteor import amp_ctx, load_model, load_tokenizer, make_optimizer, save_model
from model import KVCache


# The longest generated answer in this corpus is five digits followed by a newline.
ANSWER_SLOTS = 6
GOAL = 60
WARMUP_STEPS = 50
CHINESE_MATH_SHARE = 0.25
RECENT_CHECKPOINTS = 8


def learning_rate(step, peak, decay_steps):
    if step <= WARMUP_STEPS:
        return peak * step / WARMUP_STEPS
    progress = min((step - WARMUP_STEPS) / decay_steps, 1.0)
    return peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def mixed_stream_probabilities(chinese_active, reasoning_share=0.0, *, novels_active=True):
    math_share = 0.30 if novels_active else 1.0
    probabilities = {"math": math_share}
    if novels_active:
        probabilities.update(original_novel=0.10, other_novels=0.60)
    if chinese_active:
        probabilities["chinese_math"] = round(probabilities["math"] * CHINESE_MATH_SHARE, 6)
        probabilities["math"] = round(probabilities["math"] - probabilities["chinese_math"], 6)
    if reasoning_share:
        probabilities["math_reasoning"] = round(math_share * reasoning_share, 6)
        probabilities["math"] = round(probabilities["math"] - probabilities["math_reasoning"], 6)
    return probabilities


class MathCorpus:
    def __init__(self, root):
        self.meta = json.loads((root / "READY.json").read_text(encoding="utf-8"))
        raw = root / "equations.txt"
        index = root / "equations.offsets"
        self.groups = self.meta["equations"] // 10
        self.offsets = np.memmap(index, dtype="<u4", mode="r")
        self.bytes = np.memmap(raw, dtype="u1", mode="r")
        if (self.groups * 10 != self.meta["equations"] or len(self.offsets) != self.groups * 10 + 1
                or int(self.offsets[-1]) != self.meta["bytes"] or len(self.bytes) != self.meta["bytes"]):
            raise ValueError("Arithmetic corpus and offset table disagree")

    def batch(self, rng, size, easy=None):
        if easy is None:
            easy = size * 3 // 10
        group = rng.integers(self.groups, size=size) * 10
        slots = np.concatenate((rng.integers(0, 3, size=easy), rng.integers(3, 10, size=size - easy)))
        rows = []
        for index in rng.permutation(group + slots):
            begin, end = self.offsets[index:index + 2]
            equation = bytes(self.bytes[begin:end]).decode("ascii")
            left, right = equation.split("=", maxsplit=1)
            rows.append((left + "=", right.removesuffix("\n")))
        return rows


class MixedThreeTermBatches:
    def __init__(self, corpus, tests):
        self.corpus = corpus
        self.reserved = set()
        for case in tests:
            operands = case["prompt"].removesuffix("=").split("+")
            if len(operands) != 3 or not all(operand.isascii() and operand.isdigit() for operand in operands):
                raise ValueError("Expected three unsigned addends in each held-out prompt")
            self.reserved.add(tuple(sorted(map(int, operands))))

    def batch(self, rng, size):
        mixed = size // 2
        rows = self.corpus.batch(rng, size - mixed, easy=size * 3 // 10)
        for i in range(mixed):
            while True:
                operands = mixed_addends(rng, short=i < mixed * 3 // 10)
                if tuple(sorted(operands)) not in self.reserved:
                    break
            rng.shuffle(operands)
            rows.append(("+".join(map(str, operands)) + "=", str(sum(operands))))
        return [rows[i] for i in rng.permutation(size)]


def mixed_addends(rng, short):
    if short:
        return [int(rng.integers(10, 36)), int(rng.integers(0, 10)), int(rng.integers(1, 10))]
    return [int(rng.integers(10, 100)), int(rng.integers(10, 100)), int(rng.integers(1, 10))]


class JointArithmeticBatches:
    def __init__(self, corpus, tests, reinforce_mul_div=False):
        self.corpus = corpus
        self.reinforce_mul_div = reinforce_mul_div
        self.reserved = {
            question_key(case["family"], tuple(map(int, re.split(r"[+x/\-]", case["prompt"].removesuffix("=")))))
            for case in tests
        }

    def sample(self, family, draw):
        while True:
            operands = tuple(draw())
            if question_key(family, operands) not in self.reserved:
                return equations(family, operands)

    def batch(self, rng, size):
        easy, four_operations, same_width = (size * 3 // 10, size // 5, size // 5)
        if self.reinforce_mul_div:
            four_operations = size * 3 // 10
            same_width = size * 3 // 20
        mixed = size - easy - four_operations - same_width
        rows = self.corpus.batch(rng, easy, easy=easy)
        generator = random.Random(int(rng.integers(2**63 - 1)))
        operations = ["add", "subtract", "multiply", "divide"]
        generator.shuffle(operations)
        if self.reinforce_mul_div:
            add, subtract = generator.sample(["add", "subtract"], k=2)
            operations = ["multiply", "divide", add, "multiply", "divide", subtract]
        for i in range(four_operations):
            family = operations[i % len(operations)]
            rows.append(self.sample(family, lambda: draw_operands(generator, family, easy=False)))
        for _ in range(same_width):
            rows.append(self.sample("sum3", lambda: draw_operands(generator, "sum3", easy=False)))
        for i in range(mixed):
            short = i < (mixed + 1) // 3
            def draw_mixed():
                operands = mixed_addends(rng, short)
                rng.shuffle(operands)
                return operands
            rows.append(self.sample("sum3", draw_mixed))
        return [rows[i] for i in rng.permutation(size)]


class ArithmeticTokens:
    def __init__(self, tokenizer, eos_after_newline=False):
        self.tokenizer = tokenizer
        self.pad = tokenizer.pad_token_id
        self.end = tokenizer.encode("\n", add_special_tokens=False)[0]
        self.eos = tokenizer.eos_token_id
        self.eos_after_newline = eos_after_newline
        if eos_after_newline and (self.eos is None or self.eos in (self.pad, self.end)):
            raise ValueError("Arithmetic EOS must be distinct from padding and newline")
        self.answer_slots = ANSWER_SLOTS + int(eos_after_newline)
        self.lookup = {}
        for char in "0123456789+-x/=\n":
            encoded = tokenizer.encode(char, add_special_tokens=False)
            if len(encoded) != 1 or tokenizer.decode(encoded, clean_up_tokenization_spaces=False) != char:
                raise ValueError(f"Expected one token for {char!r}, got {encoded}")
            self.lookup[char] = encoded[0]
        for example in ("555=555\n", "1+1+1=3\n", "20x15=300\n", "1287/13=99\n", "93-65=28\n"):
            if self.encode(example) != tokenizer.encode(example, add_special_tokens=False):
                raise ValueError(f"Tokenizer merged characters in {example!r}")

    def encode(self, text):
        return [self.lookup[char] for char in text]

    def prompt_batch(self, prompts, device):
        width = max(map(len, prompts))
        encoded = [[self.pad] * (width - len(prompt)) + self.encode(prompt) for prompt in prompts]
        inputs = torch.tensor(encoded, dtype=torch.long, device=device)
        return inputs, inputs.ne(self.pad)

    def answer_ids(self, answers):
        ending = [self.end, self.eos] if self.eos_after_newline else [self.end]
        encoded = [self.encode(answer) + ending for answer in answers]
        if any(len(row) > self.answer_slots for row in encoded):
            raise ValueError("An answer exceeds the generation limit")
        return encoded

    def targets(self, answers, device):
        encoded = self.answer_ids(answers)
        return torch.tensor([row + [-100] * (self.answer_slots - len(row)) for row in encoded],
                            dtype=torch.long, device=device)

    def supervised_batch(self, rows, device):
        prompts, answers = zip(*rows)
        prompt_ids = [self.encode(prompt) for prompt in prompts]
        answer_ids = self.answer_ids(answers)
        width = max(len(prompt) + len(answer) for prompt, answer in zip(prompt_ids, answer_ids))
        inputs, labels = [], []
        for prompt, answer in zip(prompt_ids, answer_ids, strict=True):
            padding = width - len(prompt) - len(answer)
            inputs.append(prompt + answer + [self.pad] * padding)
            labels.append([-100] * len(prompt) + answer + [-100] * padding)
        return (torch.tensor(inputs, dtype=torch.long, device=device),
                torch.tensor(labels, dtype=torch.long, device=device))


@torch.no_grad()
def greedy_slots(model, inputs, mask, steps, device, targets=None, cache_amp_weights=True):
    cache = KVCache(model.config.num_hidden_layers)
    result = []
    prefix_correct = None if targets is None else torch.ones_like(targets[:, 0], dtype=torch.bool)
    with amp_ctx(device, cache_enabled=cache_amp_weights):
        for slot in range(steps):
            hidden = model.model(inputs, attention_mask=mask, cache=cache)
            inputs = model.lm_head(hidden[:, -1, :]).argmax(dim=-1, keepdim=True)
            result.append(inputs)
            if prefix_correct is not None and slot + 1 < steps:
                prefix_correct = prefix_correct & inputs[:, 0].eq(targets[:, slot])
                if not (prefix_correct & targets[:, slot + 1].ne(-100)).any():
                    break
            if slot + 1 < steps:
                mask = F.pad(mask, (0, 1), value=True)
    return torch.cat(result, dim=1)


def train_batch(model, tokens, rows, device, cache_rollout_weights=True):
    prompts, answers = zip(*rows)
    inputs, mask = tokens.prompt_batch(prompts, device)
    targets = tokens.targets(answers, device)
    return rollout_answer_loss(model, inputs, mask, targets, device, cache_rollout_weights)


def rollout_answer_loss(model, inputs, mask, targets, device, cache_rollout_weights):
    guesses = greedy_slots(model, inputs, mask, targets.size(1) - 1, device, targets,
                           cache_amp_weights=cache_rollout_weights)
    guess_count = guesses.shape[1]
    targets = targets[:, :guess_count + 1]
    # The input contains the prompt and the model's own guesses. The correct digits
    # are used only as labels. Stop scoring a row after its first erroneous token.
    correct_prefix = guesses.eq(targets[:, :-1]).cumprod(dim=1).bool()
    active = F.pad(correct_prefix, (1, 0), value=True) & targets.ne(-100)
    targets = targets.masked_fill(~active, -100)
    with amp_ctx(device, cache_enabled=False):
        hidden = model.model(torch.cat((inputs, guesses), dim=1),
                             attention_mask=F.pad(mask, (0, guess_count), value=True))
        scores = model.lm_head(hidden[:, -(guess_count + 1):, :]).float()
        loss = F.cross_entropy(scores.flatten(0, 1), targets.flatten())
    return loss


@torch.no_grad()
def evaluate(model, tokens, tests, device, path, suite_scores=None, ending_scores=None):
    model.eval()
    rows = []
    for offset in range(0, len(tests), 20):
        batch = tests[offset:offset + 20]
        inputs, mask = tokens.prompt_batch([case["prompt"] for case in batch], device)
        generated = greedy_slots(model, inputs, mask, tokens.answer_slots, device).tolist()
        for case, output in zip(batch, generated):
            legacy_output = output[:ANSWER_SLOTS]
            raw = tokens.tokenizer.decode(legacy_output, clean_up_tokenization_spaces=False)
            stop = next((i for i, token_id in enumerate(legacy_output) if token_id in (tokens.end, tokens.eos)),
                        len(legacy_output))
            answer = tokens.tokenizer.decode(legacy_output[:stop], clean_up_tokenization_spaces=False)
            terminated = stop < len(legacy_output)
            row = {**case, "model_answer": answer, "terminated": terminated,
                   "raw_six_tokens": raw, "correct": answer == case["answer"] and terminated}
            if tokens.eos_after_newline:
                target, = tokens.answer_ids([case["answer"]])
                eos_stop = output.index(tokens.eos) + 1 if tokens.eos in output else len(output)
                row.update(output_through_eos=tokens.tokenizer.decode(output[:eos_stop],
                                                                     clean_up_tokenization_spaces=False),
                           correct_with_eos=output[:len(target)] == target)
            rows.append(row)
    model.train()
    staging = path.with_suffix(".csv.part")
    with staging.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(path)
    by_family = Counter(row["family"] for row in rows if row["correct"])
    totals = Counter(row["family"] for row in rows)
    if suite_scores is not None and "suite" in rows[0]:
        by_suite = Counter(row["suite"] for row in rows if row["correct"])
        suite_totals = Counter(row["suite"] for row in rows)
        suite_scores.update({suite: [by_suite[suite], count] for suite, count in sorted(suite_totals.items())})
    if tokens.eos_after_newline and ending_scores is not None:
        ending_scores.update(correct=sum(row["correct_with_eos"] for row in rows), total=len(rows))
    return sum(by_family.values()), {family: [by_family[family], count] for family, count in sorted(totals.items())}


def checkpoints(root):
    return sorted(path for path in root.iterdir() if path.is_dir() and re.fullmatch(r"step-\d{8,}", path.name))


def expired_checkpoints(root, best_step):
    protected = {f"step-{best_step:08d}"}
    pause = root / "last_pause.json"
    if pause.is_file():
        try:
            paused_step = json.loads(pause.read_text(encoding="utf-8"))["step"]
            if type(paused_step) is not int or paused_step < 0:
                raise ValueError("invalid pause step")
            protected.add(f"step-{paused_step:08d}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Checkpoint cleanup will retry: {error}", flush=True)
            return []
    return [path for path in checkpoints(root)[:-RECENT_CHECKPOINTS] if path.name not in protected]


def save_checkpoint(root, model, tokenizer, optimizer, rng, step, best_step, best, score, status):
    final = root / f"step-{step:08d}"
    stage = root / f"{final.name}.working-{uuid.uuid4().hex}"
    save_model(model, tokenizer, stage)
    torch.save({"optimizer": optimizer.state_dict(), "step": step, "best_step": best_step,
                "best": best, "score": score, "rng": rng.bit_generator.state,
                "test_sha256": status.get("test_sha256"),
                "mixed_start_step": status.get("mixed_start_step"),
                "stream_steps": status.get("stream_steps"),
                "key_step_updates": status.get("key_step_updates"),
                "arithmetic_eos_evaluation": status.get("arithmetic_eos_evaluation"),
                "signed_arithmetic": status.get("signed_arithmetic"),
                "signed_arithmetic_evaluation": status.get("signed_arithmetic_evaluation"),
                "math_corpus_sha256": status.get("math_corpus_sha256"),
                "math_corpus_baseline": status.get("math_corpus_baseline"),
                "targeted_math_samples": status.get("targeted_math_samples", 0),
                "chinese_math_gate": status.get("chinese_math_gate")}, stage / "trainer_state.pt")
    stage.rename(final)
    write_json(root / "latest.json", {"step": step, "path": str(final), "score": score, "best_step": best_step})
    base = root.resolve()
    for old in expired_checkpoints(root, best_step):
        real = old.resolve()
        if real.parent == base and real.name == old.name and not old.is_symlink():
            try:
                shutil.rmtree(real)
            except OSError as error:
                print(f"Checkpoint cleanup will retry: {error}", flush=True)
    status["checkpoint"] = str(final)
    status["last_saved_step"] = step
    return final


def train(args):
    run = args.run.resolve()
    data = args.corpus_dir or run / "data"
    test_path = args.test_set or data / "test-100.jsonl"
    corpus = MathCorpus(data)
    test_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    if test_hash != (args.test_sha256 or corpus.meta["test_sha256"]):
        raise ValueError("The fixed set of evaluation questions changed")
    tests = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines()]
    if len(tests) != args.test_count or len({row["prompt"] for row in tests}) != args.test_count:
        raise ValueError(f"Expected {args.test_count} distinct test prompts")
    indexed_sampling = corpus.meta.get("sampling") == "indexed_stratified"
    math_corpus_sha256 = corpus.meta["data_sha256"]
    if indexed_sampling and corpus.meta["test_sha256"] != test_hash:
        raise ValueError("The indexed arithmetic corpus uses a different held-out evaluation")
    if args.mixed_three_terms:
        corpus = MixedThreeTermBatches(corpus, tests)
    if args.joint_arithmetic and not indexed_sampling:
        corpus = JointArithmeticBatches(corpus, tests, args.reinforce_mul_div)
    out = run / "checkpoints"
    reports = run / "eval"
    out.mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    latest = checkpoints(out)
    source = latest[-1] if latest else args.start_checkpoint
    chinese = None
    if args.chinese_math_corpus:
        from chinese_arithmetic_corpus import ChineseArithmeticCorpus
        chinese = ChineseArithmeticCorpus(args.chinese_math_corpus, source / "tokenizer.json")
    reasoning = None
    reasoning_share = 0.0
    reasoning_exclusive = False
    reasoning_math_only = False
    direct_teacher_forcing = False
    direct_eos_after_newline = False
    key_steps_root = None
    short_step_share = 0.0
    key_step_updates = {"full": 0, "short": 0}
    reasoning_config = run / "math-reasoning.json"
    if reasoning_config.is_file():
        from math_reasoning_corpus import MathReasoningCorpus, weighted_causal_loss
        settings = json.loads(reasoning_config.read_text(encoding="utf-8-sig"))
        reasoning_root = Path(settings["corpus"])
        reasoning_share = settings["share_of_math_steps"]
        reasoning_exclusive = settings.get("exclusive", False)
        reasoning_math_only = settings.get("math_only", False)
        direct_teacher_forcing = settings.get("direct_teacher_forcing", False)
        direct_eos_after_newline = settings.get("direct_eos_after_newline", False)
        if not all(isinstance(value, bool) for value in
                   (reasoning_exclusive, reasoning_math_only, direct_teacher_forcing, direct_eos_after_newline)):
            raise ValueError("The reasoning mode flags must be booleans")
        if not 0 < reasoning_share < 1 - CHINESE_MATH_SHARE:
            raise ValueError("The solution share leaves no room for the other math streams")
        if "key_steps_corpus" in settings:
            key_steps_root = Path(settings["key_steps_corpus"])
            short_step_share = settings["short_share_of_reasoning_steps"]
            if isinstance(short_step_share, bool) or not 0 < short_step_share < 1:
                raise ValueError("The short step share must leave room for full solutions")
        reasoning = MathReasoningCorpus(reasoning_root, source / "tokenizer.json", test_hash, key_steps_root)
    adaptive = None
    checkpoint_direct = False
    adaptive_config = run / "adaptive-math.json"
    if adaptive_config.is_file():
        from adaptive_math import AdaptiveMath
        adaptive_settings = json.loads(adaptive_config.read_text(encoding="utf-8-sig"))
        checkpoint_direct = adaptive_settings.get("checkpoint_direct", False)
        if not isinstance(checkpoint_direct, bool):
            raise ValueError("The direct arithmetic checkpointing flag must be a boolean")
        if not args.novel_corpus or not chinese or args.chinese_math_min_correct is None or reasoning_exclusive:
            raise ValueError("Adaptive math requires the novel and Chinese corpora and a score gate")
        adaptive = AdaptiveMath(run / "targeted-math", tests, test_hash,
                                interval=adaptive_settings["interval_seconds"], share=adaptive_settings["target_share"])
    signed = None
    signed_config = run / "signed-arithmetic.json"
    if signed_config.is_file():
        from signed_arithmetic import SignedArithmetic
        signed_settings = json.loads(signed_config.read_text(encoding="utf-8-sig"))
        signed = SignedArithmetic(Path(signed_settings["corpus"]), signed_settings["share_of_direct_rows"])
    novels = None
    if args.novel_corpus and (not reasoning_math_only or adaptive):
        from novel_arithmetic_corpus import NovelCorpus
        novels = NovelCorpus(args.novel_corpus, source / "tokenizer.json", args.novel_block_size)
    novels_active = novels is not None and adaptive is None
    collect_stream_metrics = novels is not None or reasoning is not None or signed is not None
    phase = "novel-arithmetic" if novels else "arithmetic"
    if reasoning_exclusive:
        phase = "math-reasoning"
    elif reasoning_math_only:
        phase = "direct-and-reasoned-math"
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    status = {"stage": "loading", "started_from": str(args.start_checkpoint), "resume_source": str(source),
              "goal": args.goal_correct, "test_rows": len(tests), "batch_size": args.batch_size,
              "peak_learning_rate": args.lr, "decay_steps": args.decay_steps,
              "optimizer_runtime": args.optimizer_runtime,
              "rollout_weight_cache": args.rollout_weight_cache,
              "direct_math_supervision": "teacher_forcing" if direct_teacher_forcing else "greedy_rollout",
              "direct_math_answer_ending": "newline_eos" if direct_eos_after_newline else "newline",
              "trim_reserved_gib": args.trim_reserved_gib,
              "test_set": str(test_path), "test_sha256": test_hash, "corpus_dir": str(data),
              "joint_arithmetic": args.joint_arithmetic,
              "reinforce_mul_div": args.reinforce_mul_div,
              "arithmetic_sampling": "indexed_stratified" if indexed_sampling else "existing",
              "math_corpus_sha256": math_corpus_sha256,
              "phase": phase,
              "start_not_before": args.not_before.isoformat(), "pid": os.getpid()}
    if chinese:
        status.update(chinese_math_corpus=str(args.chinese_math_corpus),
                      chinese_share_of_math_steps=CHINESE_MATH_SHARE,
                      chinese_intro_examples_per_batch=chinese.intro_count(args.batch_size))
    if reasoning:
        status["math_reasoning"] = {"corpus": str(reasoning_root), "exclusive": reasoning_exclusive,
                                    "math_only": reasoning_math_only, "scratchpad_markers": reasoning.scratchpad_markers,
                                    "share_of_math_steps": 1.0 if reasoning_exclusive else reasoning_share,
                                    "batch_size": 2, "max_tokens": reasoning.max_width}
        if reasoning.division_format:
            status["math_reasoning"]["division_format"] = reasoning.division_format
        if key_steps_root is not None:
            status["math_reasoning"].update(key_steps_corpus=str(key_steps_root),
                                            short_share_of_reasoning_steps=short_step_share,
                                            key_token_weight=reasoning.key_steps["key_weight"],
                                            short_families=reasoning.key_steps["short_families"])
            if reasoning.short_bring_down_rows:
                status["math_reasoning"]["short_division_bring_down_rows"] = reasoning.short_bring_down_rows
            if reasoning.key_steps.get("emphasis_weight"):
                status["math_reasoning"]["emphasis_token_weight"] = reasoning.key_steps["emphasis_weight"]
            status["key_step_updates"] = key_step_updates
    if adaptive:
        status.update(targeted_math=adaptive.review, targeted_math_samples=0,
                      direct_gradient_checkpointing=checkpoint_direct)
    if signed:
        signed_status = {"corpus": str(signed.root), "test_sha256": signed.info["test_sha256"],
                         "share_of_direct_rows": signed.share, "batches": 0, "phase": signed.phase(0),
                         "samples_by_family": dict.fromkeys(signed.ranges, 0)}
        status["signed_arithmetic"] = signed_status
    gate = None
    if args.chinese_math_min_correct is not None:
        gate = {"minimum_correct": args.chinese_math_min_correct,
                "corpus": str(args.chinese_math_corpus.resolve()), "opened_at_step": None, "score": None}
        status["chinese_math_gate"] = gate
    chinese_active = chinese is not None and gate is None

    def report(**updates):
        status.update(updates, observed_at=datetime.now().astimezone().isoformat())
        write_json(run / "status.json", status)

    report()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    model = load_model(source, device)
    tokenizer = load_tokenizer(source)
    tokens = ArithmeticTokens(tokenizer, eos_after_newline=direct_eos_after_newline)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}]
    if args.optimizer_runtime == "gpu":
        optimizer = make_optimizer(groups, args.lr, "adamw8bit", device)
    else:
        from b143_optimizer_modes import optimizer_for_mode
        optimizer = optimizer_for_mode(groups, args.lr, args.optimizer_runtime)
    step, best_step, best, score = 0, 0, -1, 0
    mix_start = 0
    switched_math_corpus = False
    stream_steps = Counter({"math": 0, "original_novel": 0, "other_novels": 0})
    if latest or args.resume_optimizer:
        state = torch.load(source / "trainer_state.pt", map_location="cpu", mmap=True, weights_only=True)
        step = best_step = state["step"]
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        if latest:
            if state.get("test_sha256") not in (None, test_hash):
                raise ValueError("Cannot resume a checkpoint with a different evaluation set in the same run")
            best_step, best, score = (state[key] for key in ("best_step", "best", "score"))
            if direct_eos_after_newline and state.get("arithmetic_eos_evaluation"):
                status["arithmetic_eos_evaluation"] = state["arithmetic_eos_evaluation"]
            saved_signed = state.get("signed_arithmetic")
            if signed and saved_signed and saved_signed["corpus"] == signed_status["corpus"] and (
                    saved_signed["test_sha256"] == signed_status["test_sha256"]):
                signed_status.update(batches=saved_signed["batches"],
                                     phase=signed.phase(saved_signed["batches"]),
                                     samples_by_family=saved_signed["samples_by_family"])
                if state.get("signed_arithmetic_evaluation"):
                    status["signed_arithmetic_evaluation"] = state["signed_arithmetic_evaluation"]
            switched_math_corpus = indexed_sampling and state.get("math_corpus_sha256") != math_corpus_sha256
            if not switched_math_corpus and state.get("math_corpus_baseline"):
                status["math_corpus_baseline"] = state["math_corpus_baseline"]
            saved_gate = state.get("chinese_math_gate")
            if (gate and saved_gate and saved_gate["corpus"] == gate["corpus"]
                    and saved_gate["minimum_correct"] == gate["minimum_correct"]
                    and saved_gate["opened_at_step"] is not None and saved_gate["opened_at_step"] <= step
                    and saved_gate["score"] >= gate["minimum_correct"]):
                gate.update(saved_gate)
                chinese_active = True
            if adaptive:
                status["targeted_math_samples"] = state.get("targeted_math_samples", 0)
            if collect_stream_metrics:
                if state.get("mixed_start_step") is not None:
                    mix_start = state["mixed_start_step"]
                stream_steps.update(state.get("stream_steps") or {})
                if key_steps_root is not None:
                    key_step_updates.update(state.get("key_step_updates") or {})
        elif collect_stream_metrics:
            mix_start = step
        del state
        status.update(checkpoint=str(source), last_saved_step=step)
        print(f"Resumed isolated math at step {step} from {source}", flush=True)
        if latest:
            status.update(correct=score, best_correct=best)
            if not collect_stream_metrics and gate is None and score >= args.goal_correct:
                report(stage="passed", step=step)
                return
    if adaptive:
        novels_active = chinese_active
        status["phase"] = "novel-and-chinese-math" if novels_active else "adaptive-math"
    if collect_stream_metrics:
        if chinese:
            stream_steps.setdefault("chinese_math", 0)
        if reasoning:
            stream_steps.setdefault("math_reasoning", 0)
        if novels:
            status["novel_block_size"] = novels.width
        probabilities = ({"math_reasoning": 1.0} if reasoning_exclusive else
                         mixed_stream_probabilities(chinese_active, reasoning_share, novels_active=novels_active))
        status.update(mixed_start_step=mix_start, stream_steps=dict(stream_steps), stream_probabilities=probabilities)

    def assess(current_step, path=None, include_novel=True):
        path = path or reports / f"step-{current_step:08d}.csv"
        report(stage="evaluating", step=current_step)
        suites = {}
        ending_scores = {}
        count, families = evaluate(model, tokens, tests, device, path, suite_scores=suites, ending_scores=ending_scores)
        print(f"[eval] step {current_step}: {count}/{len(tests)}; {families}; {suites}; {path}", flush=True)
        if ending_scores:
            status["arithmetic_eos_evaluation"] = {"step": current_step, **ending_scores}
            print(f"[arithmetic eos] step {current_step}: {ending_scores['correct']}/{ending_scores['total']}",
                  flush=True)
        if novels_active and include_novel and not reasoning_exclusive:
            novel_loss = novels.validation_loss(model, device)
            print(f"[novel eval] step {current_step}: val_loss={novel_loss:.6f}", flush=True)
            status["novel_validation_loss"] = novel_loss
        report(correct=count, last_evaluation_step=current_step, answers=str(path), by_family=families, by_suite=suites)
        return count

    def assess_signed(current_step):
        path = reports / f"signed-arithmetic-step-{current_step:08d}.csv"
        ending_scores = {}
        count, by_family = evaluate(model, tokens, signed.tests, device, path, ending_scores=ending_scores)
        status["signed_arithmetic_evaluation"] = {"step": current_step, "correct": count,
                                                  "total": len(signed.tests), "by_family": by_family,
                                                  "correct_with_eos": ending_scores.get("correct"),
                                                  "answers": str(path)}
        print(f"[signed arithmetic] step {current_step}: {count}/{len(signed.tests)}; {by_family}; {path}", flush=True)

    if switched_math_corpus:
        baseline = reports / f"math-baseline-{math_corpus_sha256[:8]}-step-{step:08d}.csv"
        score = assess(step, baseline, include_novel=False)
        status["math_corpus_baseline"] = {"step": step, "correct": score, "answers": str(baseline)}
        if score > best:
            best_step, best = step, score
    elif not latest:
        score = best = assess(step)
        if not collect_stream_metrics and gate is None and score >= args.goal_correct:
            report(stage="passed", step=step, checkpoint=str(source), last_saved_step=step, best_correct=best)
            return
    if signed and "signed_arithmetic_evaluation" not in status:
        report(stage="evaluating", step=step)
        assess_signed(step)
    report(stage="training", step=step, best_correct=best)
    log_start = time.monotonic()
    log_loss = log_samples = log_data_tokens = log_supervised_tokens = 0
    log_steps = 0
    stream_loss = Counter()
    stream_log_steps = Counter()
    trim_count = 0
    trim_limit = args.trim_reserved_gib * 2**30
    while True:
        if (run / "STOP").exists():
            if step > status.get("last_saved_step", 0):
                save_checkpoint(out, model, tokenizer, optimizer, rng, step, best_step, best, score, status)
            if status.get("last_saved_step") == step:
                write_json(out / "last_pause.json", {"step": step})
            report(stage="stopped", step=step)
            return
        if trim_limit and torch.cuda.memory_reserved(device) > trim_limit:
            torch.cuda.empty_cache()
            trim_count += 1
        rate = learning_rate(step - mix_start + 1, args.lr, args.decay_steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        key_step_mode = None
        signed_families = ()
        stream = "math_reasoning" if reasoning_exclusive else "math"
        if novels_active and not reasoning_exclusive:
            draw = rng.random()
            if draw < 0.10:
                stream = "original_novel"
            elif draw < 0.70:
                stream = "other_novels"
        if stream == "math" and (chinese_active or reasoning):
            draw = rng.random()
            chinese_share = CHINESE_MATH_SHARE if chinese_active else 0.0
            if draw < chinese_share:
                stream = "chinese_math"
            elif draw < chinese_share + reasoning_share:
                stream = "math_reasoning"
        if stream == "math":
            rows = corpus.batch(rng, args.batch_size)
            if adaptive and not chinese_active and adaptive.rows:
                rows, targeted = adaptive.mix(rng, rows)
                status["targeted_math_samples"] += targeted
            elif signed:
                rows, signed_families = signed.mix(rng, rows, signed_status["batches"])
            log_data_tokens += sum(len(prompt) + len(answer) + 1 + direct_eos_after_newline for prompt, answer in rows)
            if direct_teacher_forcing:
                model.model.gradient_checkpointing = checkpoint_direct
                inputs, labels = tokens.supervised_batch(rows, device)
                # Right padding is invisible to supervised positions under causal attention.
                with amp_ctx(device, cache_enabled=False):
                    loss = model(inputs, labels=labels)[1]
            else:
                loss = train_batch(model, tokens, rows, device, cache_rollout_weights=args.rollout_weight_cache)
        elif stream == "chinese_math":
            inputs, mask, targets, count = chinese.batch(rng, args.batch_size, ANSWER_SLOTS, device)
            log_data_tokens += count
            loss = rollout_answer_loss(model, inputs, mask, targets, device, args.rollout_weight_cache)
        elif stream == "math_reasoning":
            model.model.gradient_checkpointing = True
            if key_steps_root is None:
                inputs, labels, count, supervised = reasoning.batch(rng, device)
                with amp_ctx(device, cache_enabled=False):
                    loss = model(inputs, labels=labels)[1]
            else:
                short = rng.random() < short_step_share
                key_step_mode = "short" if short else "full"
                inputs, labels, weights, count, supervised = reasoning.key_step_batch(rng, device, short)
                with amp_ctx(device, cache_enabled=False):
                    logits = model(inputs)[0]
                    loss = weighted_causal_loss(logits, labels, weights)
                del logits
            log_data_tokens += count
            log_supervised_tokens += supervised
        else:
            model.model.gradient_checkpointing = True
            batch = novels.batch(stream, rng, device)
            log_data_tokens += batch.numel()
            with amp_ctx(device, cache_enabled=False):
                loss = model(batch, labels=batch)[1]
        loss.backward()
        model.model.gradient_checkpointing = False
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if key_step_mode is not None:
            key_step_updates[key_step_mode] += 1
        if signed_families:
            signed_status["batches"] += 1
            signed_status["phase"] = signed.phase(signed_status["batches"])
            for family in signed_families:
                signed_status["samples_by_family"][family] += 1
        step += 1
        log_steps += 1
        value = float(loss.detach())
        log_loss += value
        log_samples += args.batch_size if stream in ("math", "chinese_math") else 0
        if collect_stream_metrics:
            stream_steps[stream] += 1
            status["stream_steps"] = dict(stream_steps)
            stream_loss[stream] += value
            stream_log_steps[stream] += 1
        if step % 10 == 0:
            elapsed = time.monotonic() - log_start
            speed = log_samples / elapsed
            vram = torch.cuda.max_memory_allocated(device) / 2**30
            if collect_stream_metrics:
                losses = {source: round(total / stream_log_steps[source], 6) for source, total in stream_loss.items()}
                data_rate = log_data_tokens / elapsed
                reserved = torch.cuda.max_memory_reserved(device) / 2**30
                current_reserved = torch.cuda.memory_reserved(device) / 2**30
                print(f"step {step}: loss_by_stream={losses} updates={dict(stream_steps)} lr={rate:.2e} "
                      f"{data_rate:,.1f} data_tok/s peak={vram:.2f} GiB reserved={reserved:.2f} GiB",
                      flush=True)
                throughput = {}
                if reasoning_exclusive:
                    print(f"[reasoning speed] step {step}: steps={log_steps} input_tokens={log_data_tokens} "
                          f"supervised_tokens={log_supervised_tokens} seconds={elapsed:.6f}", flush=True)
                    throughput["supervised_tokens_per_second"] = round(log_supervised_tokens / elapsed, 2)
                elif reasoning_math_only and direct_teacher_forcing:
                    print(f"[math mix speed] step {step}: steps={log_steps} input_tokens={log_data_tokens} "
                          f"seconds={elapsed:.6f}", flush=True)
                report(stage="training", step=step, training_loss_by_stream=losses, learning_rate=rate,
                       peak_allocated_gib=round(vram, 3), peak_reserved_gib=round(reserved, 3),
                       current_reserved_gib=round(current_reserved, 3), allocator_trim_count=trim_count,
                       data_tokens_per_second=round(data_rate, 2), **throughput)
                stream_loss.clear()
                stream_log_steps.clear()
            else:
                print(f"step {step}: loss={log_loss / log_steps:.4f} lr={rate:.2e} {speed:.1f} equations/s peak={vram:.2f} GiB",
                      flush=True)
                report(stage="training", step=step, training_loss=log_loss / log_steps, learning_rate=rate,
                       equations_per_second=round(speed, 2), peak_allocated_gib=round(vram, 3))
            log_loss = log_samples = log_steps = log_data_tokens = log_supervised_tokens = 0
            log_start = time.monotonic()
        review_due = adaptive is not None and not chinese_active and adaptive.due()
        if step % args.eval_every and not review_due:
            continue
        score = assess(step)
        if signed:
            assess_signed(step)
        if score > best:
            best_step, best = step, score
        report(stage="saving", best_correct=best, best_step=best_step)
        opening_chinese = (not reasoning_exclusive and gate is not None and not chinese_active
                           and score >= gate["minimum_correct"])
        if opening_chinese:
            gate.update(opened_at_step=step, score=score)
        save_checkpoint(out, model, tokenizer, optimizer, rng, step, best_step, best, score, status)
        if review_due and not opening_chinese:
            status["targeted_math"] = adaptive.refresh(Path(status["answers"]), step, score=score)
        if opening_chinese:
            chinese_active = True
            if adaptive:
                novels_active = True
                status["phase"] = "novel-and-chinese-math"
            if collect_stream_metrics:
                status["stream_probabilities"] = mixed_stream_probabilities(
                    chinese_active, reasoning_share, novels_active=novels_active)
            print(f"[chinese math] enabled after checkpoint {step}: {score}/{len(tests)}", flush=True)
        passed = not collect_stream_metrics and gate is None and score >= args.goal_correct
        report(stage="passed" if passed else "training", step=step)
        if passed:
            return
        log_start = time.monotonic()
        log_loss = log_samples = log_steps = log_data_tokens = log_supervised_tokens = 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start-checkpoint", type=Path, required=True)
    parser.add_argument("--corpus-dir", type=Path)
    parser.add_argument("--test-set", type=Path)
    parser.add_argument("--test-sha256")
    parser.add_argument("--resume-optimizer", action="store_true")
    parser.add_argument("--mixed-three-terms", action="store_true")
    parser.add_argument("--joint-arithmetic", action="store_true")
    parser.add_argument("--reinforce-mul-div", action="store_true")
    parser.add_argument("--chinese-math-corpus", type=Path)
    parser.add_argument("--chinese-math-min-correct", type=int)
    parser.add_argument("--novel-corpus", type=Path)
    parser.add_argument("--novel-block-size", type=int, default=1024)
    parser.add_argument("--optimizer-runtime", choices=("gpu", "gpu-one-sync", "host-1g", "host-all"), default="gpu")
    parser.add_argument("--rollout-weight-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trim-reserved-gib", type=float, default=0.0)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--goal-correct", type=int, default=GOAL)
    parser.add_argument("--not-before", type=datetime.fromisoformat, required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--decay-steps", type=int, default=249_500)
    parser.add_argument("--seed", type=int, default=1431400)
    args = parser.parse_args()
    gate_config = args.run / "chinese-math-gate.json"
    if gate_config.is_file():
        settings = json.loads(gate_config.read_text(encoding="utf-8-sig"))
        if args.test_sha256 != settings["test_sha256"] or args.test_count != settings["test_count"]:
            parser.error("Chinese math gate requires its configured fixed evaluation set")
        configured_corpus = Path(settings["corpus"])
        configured_score = settings["minimum_correct"]
        if (args.chinese_math_corpus is not None and args.chinese_math_corpus.resolve() != configured_corpus.resolve()
                or args.chinese_math_min_correct is not None and args.chinese_math_min_correct != configured_score):
            parser.error("Chinese math arguments disagree with the run's gate configuration")
        args.chinese_math_corpus = configured_corpus
        args.chinese_math_min_correct = configured_score
    if args.not_before.utcoffset() is None or datetime.now().astimezone() < args.not_before:
        parser.error("The scheduled start time has not arrived")
    if bool(args.test_set) != bool(args.test_sha256):
        parser.error("Provide the evaluation set and its SHA-256 together")
    if not 1 <= args.goal_correct <= args.test_count or (args.mixed_three_terms and args.joint_arithmetic):
        parser.error("Invalid goal count or conflicting sampling modes")
    if args.chinese_math_min_correct is not None and (
        not args.chinese_math_corpus or not 1 <= args.chinese_math_min_correct <= args.test_count
    ):
        parser.error("A Chinese math gate requires a corpus and a valid target score")
    if args.novel_corpus and (not args.resume_optimizer or not args.joint_arithmetic or not 2 <= args.novel_block_size <= 1024):
        parser.error("Novel mixing requires joint arithmetic, a resumable optimizer, and a valid novel block size")
    if args.reinforce_mul_div and not args.joint_arithmetic:
        parser.error("Extra multiplication and division require joint arithmetic")
    if args.trim_reserved_gib < 0:
        parser.error("The allocator trim threshold must be nonnegative")
    if args.batch_size <= 0 or args.batch_size % 10 or args.eval_every < 1 or args.lr <= 0 or args.decay_steps < 1:
        parser.error("Use a positive batch divisible by ten, evaluation interval, and learning rate")
    train(args)


if __name__ == "__main__":
    main()
