#!/usr/bin/env python
"""
meteor-lm: train a Llama-architecture Transformer from scratch on a novel (epub),
then chat with it using the standard system / user / assistant message format.

  python meteor.py info
  python meteor.py prepare                      # novel/*.epub + data/sft_custom.jsonl -> data/
  python meteor.py pretrain --preset b082       # -> ckpt/pretrain/{best,last}
  python meteor.py sft                          # -> ckpt/sft/{best,last}
  python meteor.py generate --prompt "黑猫正在奔跑著。"
  python meteor.py chat

Layout (all relative to this file): novel/ data/ ckpt/

The Transformer itself is hand-written in model.py (RMSNorm, RoPE, GQA attention, SwiGLU, KV cache).
The saved checkpoints are plain Hugging Face folders (Llama config + safetensors + fast tokenizer
with a ChatML chat_template), so AutoModelForCausalLM.from_pretrained and
tokenizer.apply_chat_template work on them directly.
"""
import argparse
import contextlib
import json
import math
import posixpath
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import torch

from model import ATTN_IMPLS, LlamaConfig, LlamaForCausalLM

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stdin, "reconfigure") and not sys.stdin.isatty():
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent

EOT = "<|endoftext|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_SYSTEM = "你是Meteor，一个在小说上训练的语言模型。"

CHAT_TEMPLATE = (
    "{%- if messages[0]['role'] != 'system' %}"
    "{{- '<|im_start|>system\\n__SYS__<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for m in messages %}"
    "{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
).replace("__SYS__", DEFAULT_SYSTEM)

# hidden / layers / heads / kv_heads / intermediate; batch & accum are micro-batch defaults at block 1024.
PRESETS = {
    "tiny":  dict(hidden=256,  layers=6,  heads=4,  kv=2, inter=704,  lr=1e-3,   batch=8, accum=1),
    "small": dict(hidden=512,  layers=12, heads=8,  kv=4, inter=1408, lr=6e-4,   batch=8, accum=1),
    "base":  dict(hidden=1024, layers=16, heads=16, kv=4, inter=2816, lr=3e-4,   batch=4, accum=2),   # fits a 6 GB card
    "max16": dict(hidden=1536, layers=28, heads=12, kv=4, inter=4096, lr=1.5e-4, batch=4, accum=2),   # ~0.72B
    "b082":  dict(hidden=1536, layers=32, heads=12, kv=4, inter=4096, lr=1.0e-4, batch=1, accum=8),   # ~0.82B, 16 GB
}

OPTIMS = ("auto", "adamw", "adamw8bit")
# bytes per parameter for fp32 weights + fp32 grads + optimizer state
STATE_BYTES = {"adamw": 16, "adamw8bit": 10}


# --------------------------------------------------------------------------- utils
def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def amp_dtype(device):
    """bf16 on Ampere+, fp16 (with GradScaler) on older GPUs such as Turing."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def amp_ctx(device):
    dt = amp_dtype(device)
    return torch.autocast(device_type="cuda", dtype=dt) if dt else contextlib.nullcontext()


def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def load_model(path, device, dtype=torch.float32, attn="sdpa"):
    return LlamaForCausalLM.from_pretrained(path, device, dtype).set_attention(attn)


def enable_ckpt(model):
    """Activation (gradient) checkpointing: recompute each layer in backward instead of storing its activations."""
    model.gradient_checkpointing_enable()


def build_config(preset, tok, max_pos):
    p = PRESETS[preset]
    vocab = int(math.ceil(len(tok) / 64) * 64)
    return LlamaConfig(
        vocab_size=vocab,
        hidden_size=p["hidden"],
        intermediate_size=p["inter"],
        num_hidden_layers=p["layers"],
        num_attention_heads=p["heads"],
        num_key_value_heads=p["kv"],
        max_position_embeddings=max_pos,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        bos_token_id=tok.convert_tokens_to_ids(EOT),
        eos_token_id=tok.convert_tokens_to_ids(IM_END),
        pad_token_id=tok.convert_tokens_to_ids(EOT),
    )


def count_params(cfg):
    with torch.device("meta"):
        m = LlamaForCausalLM(cfg)
    return sum(p.numel() for p in m.parameters())


def have_bnb():
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:
        return False


def resolve_optim(optim, cfg, batch, block, device):
    """
    'auto' -> fp32 AdamW if it fits in the VRAM this process can actually get (free + what it already holds,
    so the desktop / other programs are accounted for); otherwise 8-bit AdamW when bitsandbytes is installed.
    Call after the model is on the GPU.
    """
    if optim != "auto":
        return optim
    if device.type != "cuda":
        return "adamw"
    free, _ = torch.cuda.mem_get_info(device)
    budget = (free + torch.cuda.memory_reserved(device)) / 2**30
    _, need = estimate_train_gb(cfg, batch, block, "adamw")
    if need <= budget:
        print(f"available VRAM ~{budget:.1f} GB, fp32 AdamW needs ~{need:.1f} GB -> adamw")
        return "adamw"
    if have_bnb():
        print(f"available VRAM ~{budget:.1f} GB < ~{need:.1f} GB for fp32 AdamW -> adamw8bit (bitsandbytes)")
        return "adamw8bit"
    print(f"WARNING: available VRAM ~{budget:.1f} GB < ~{need:.1f} GB for fp32 AdamW; "
          f"`pip install bitsandbytes` enables --optim adamw8bit")
    return "adamw"


def make_optimizer(groups, lr, optim, device):
    if optim == "adamw8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.95))
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=(device.type == "cuda"))


def estimate_train_gb(cfg, batch, block, optim="adamw"):
    """fp32 weights + grads + optimizer state (16 B/param for AdamW, 10 for 8-bit AdamW) + activations (gradient checkpointing)."""
    n = count_params(cfg)
    states = n * STATE_BYTES[optim]
    h, L, v, i = cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size, cfg.intermediate_size
    ckpt = L * batch * block * h * 2                       # layer-boundary activations (16-bit)
    one_layer = batch * block * (h * 12 + i * 4) * 2       # recompute of a single layer
    logits = batch * block * v * 10                        # fp16 logits + fp32 upcast + grad
    total = states + ckpt + one_layer + logits + 0.6 * 2**30  # CUDA context / fragmentation slack
    return n, total / 2**30


def save_model(model, tok, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    tok.save_pretrained(str(path))


# --------------------------------------------------------------------------- epub
class _ChapterParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.paras = []
        self._tag = None
        self._buf = []
        self._in_body = False

    def handle_starttag(self, tag, attrs):
        if tag == "body":
            self._in_body = True
        if self._in_body and tag in ("h1", "h2", "h3", "p"):
            self._close()
            self._tag = tag

    def handle_endtag(self, tag):
        if tag == self._tag:
            self._close()

    def handle_data(self, data):
        if self._tag:
            self._buf.append(data)

    def _close(self):
        if self._tag is None:
            return
        text = " ".join("".join(self._buf).split())
        if text:
            if self._tag == "h1" and not self.title:
                self.title = text
            else:
                self.paras.append(text)
        self._tag, self._buf = None, []


CREDIT_RE = re.compile(r"^(台版|转自|图源|扫图|录入|修图|校对|翻译|轻之国度|本书|仅供)")
SECTION_RE = re.compile(r"^\d{1,2}[\.．]\s*\S.{0,30}$")


def read_epub(path):
    """Return [{title, paras, sections}] in reading order. sections[i] is the nearest preceding '1.xxx' heading."""
    with zipfile.ZipFile(path) as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = container.find(".//{*}rootfile").get("full-path")
        opf = ET.fromstring(z.read(opf_path))
        base = posixpath.dirname(opf_path)
        manifest = {i.get("id"): i.get("href") for i in opf.findall(".//{*}manifest/{*}item")}
        order = [manifest[r.get("idref")] for r in opf.findall(".//{*}spine/{*}itemref") if r.get("idref") in manifest]
        if not order:
            order = sorted(n for n in z.namelist() if n.lower().endswith((".html", ".xhtml")))
            base = ""
        chapters = []
        for href in order:
            name = posixpath.normpath(posixpath.join(base, unquote(href)))
            if not name.lower().endswith((".html", ".xhtml", ".htm")):
                continue
            parser = _ChapterParser()
            parser.feed(z.read(name).decode("utf-8", errors="replace"))
            parser.close()
            paras, sections, section = [], [], ""
            for p in parser.paras:
                if len(p) < 60 and CREDIT_RE.match(p):
                    continue
                if SECTION_RE.match(p):
                    section = p
                paras.append(p)
                sections.append(section)
            if sum(len(p) for p in paras) < 300:
                continue
            chapters.append(dict(title=parser.title or Path(name).stem, paras=paras, sections=sections))
    return chapters


# --------------------------------------------------------------------------- tokenizer
def train_tokenizer(texts, vocab_size, out_dir):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT, IM_START, IM_END],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    def corpus():
        for t in texts:
            for line in t.split("\n"):
                yield line + "\n"
        for _ in range(50):
            yield "system\nuser\nassistant\n"

    tk.train_from_iterator(corpus(), trainer)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        bos_token=EOT,
        eos_token=IM_END,
        pad_token=EOT,
        additional_special_tokens=[IM_START],
    )
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(str(out_dir))
    return tok


def render_segments(messages):
    """Mirror of CHAT_TEMPLATE, returning (text, train_on_it) pieces so that only assistant replies get loss."""
    msgs = list(messages)
    segs = []
    if msgs[0]["role"] != "system":
        segs.append((f"{IM_START}system\n{DEFAULT_SYSTEM}{IM_END}\n", False))
    for m in msgs:
        if m["role"] == "assistant":
            segs.append((f"{IM_START}assistant\n", False))
            segs.append((m["content"] + IM_END, True))
            segs.append(("\n", False))
        else:
            segs.append((f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n", False))
    return segs


def encode_chat(tok, messages):
    ids, labels = [], []
    for text, train in render_segments(messages):
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if train else [-100] * len(t)
    return ids, labels


# --------------------------------------------------------------------------- sft data
IDENTITY = [
    ("你好", "你好，我是Meteor，一个在小说上训练的语言模型。"),
    ("你是谁？", "我是Meteor，一个由小说文本训练出来的语言模型。"),
    ("你叫什么名字？", "我叫Meteor。"),
    ("介绍一下你自己。", "我是Meteor，一个从零开始训练的Transformer语言模型，读过一本小说，会续写小说里的文字。"),
    ("你能做什么？", "我可以接着一段小说文字继续往下写，也可以回答这段文字出自小说的哪一部分。"),
    ("你是人类吗？", "不是，我是一个语言模型。"),
    ("谢谢", "不客气。"),
    ("再见", "再见。"),
]

CONTINUE_PROMPTS = [
    "请接着写下面这段小说：\n{p}",
    "续写下面的文字：\n{p}",
    "接着往下写：\n{p}",
    "{p}\n\n请继续。",
]
WHERE_PROMPTS = [
    "下面这段话出自小说的哪一部分？\n{p}",
    "这段文字出自哪一章？\n{p}",
    "请说出这段话的出处：\n{p}",
]


def gather(paras, start, lo, hi, rng):
    """Join consecutive paragraphs from `start` until the length reaches a random target in [lo, hi]."""
    target = rng.randint(lo, hi)
    out, j = [], start
    while j < len(paras) and sum(len(x) + 1 for x in out) < target:
        out.append(paras[j])
        j += 1
    return "\n".join(out), j


def build_auto_sft(chapters, n, rng):
    pool = [(ci, i) for ci, ch in enumerate(chapters) for i in range(len(ch["paras"]) - 3)]
    rows, tries = [], 0
    while len(rows) < n and tries < n * 20:
        tries += 1
        ci, i = rng.choice(pool)
        ch = chapters[ci]
        passage, j = gather(ch["paras"], i, 60, 160, rng)
        if not 30 <= len(passage) <= 400:
            continue
        if rng.random() < 0.75:
            cont, _ = gather(ch["paras"], j, 80, 240, rng)
            if not 30 <= len(cont) <= 500:
                continue
            q, a = rng.choice(CONTINUE_PROMPTS).format(p=passage), cont
        else:
            sec = ch["sections"][i]
            a = f"出自《{ch['title']}》" + (f"的「{sec}」。" if sec else "。")
            q = rng.choice(WHERE_PROMPTS).format(p=passage)
        rows.append(chat_row(q, a))
    return rows


def chat_row(user, assistant):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


ROLES = ("system", "user", "assistant")


def read_dialogues(path):
    """
    JSONL, one dialogue per line:
      {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    {"prompt": "...", "response": "..."} is accepted as a single-turn shorthand.
    Errors are reported with file:line so hand-written files are easy to fix.
    """
    path = Path(path)
    if path.suffix.lower() != ".jsonl":
        sys.exit(f"{path}: dialogue files must be JSONL (one JSON object per line)")
    rows = []
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name}:{no}"
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            sys.exit(f"{where}: invalid JSON ({e.msg}, column {e.colno})")
        if isinstance(r, dict) and "prompt" in r and "response" in r:
            r = chat_row(r["prompt"], r["response"])
        msgs = r.get("messages") if isinstance(r, dict) else None
        if not isinstance(msgs, list) or not msgs:
            sys.exit(f'{where}: expected {{"messages": [...]}}')
        clean = []
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
                sys.exit(f'{where}: every message needs "role" (system/user/assistant) and a string "content"')
            if not m["content"].strip():
                sys.exit(f"{where}: empty content")
            clean.append({"role": m["role"], "content": m["content"].strip()})
        if any(m["role"] == "system" for m in clean[1:]):
            sys.exit(f"{where}: a system message may only be the first message")
        if clean[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in clean):
            sys.exit(f"{where}: needs at least one user message and must end with an assistant message")
        rows.append({"messages": clean})
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------------------- training loop
def run_training(model, tok, device, *, next_batch, evaluate, total_steps, lr, warmup, weight_decay,
                 accum, eval_every, patience, out_dir, resume, optim="adamw", save_last_every=1,
                 log_every=10, grad_clip=1.0):
    out_dir = Path(out_dir)
    n_evals = 0
    dt = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = make_optimizer(
        [{"params": decay, "weight_decay": weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
        lr, optim, device,
    )

    step, best, bad = 0, float("inf"), 0
    state_path = out_dir / "last" / "trainer_state.pt"
    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st.get("optim", optim) == optim:
            opt.load_state_dict(st["opt"])
        else:
            print(f"WARNING: checkpoint was trained with {st['optim']}, now {optim}; optimizer state reset")
        step, best, bad = st["step"], st["best"], st["bad"]
        print(f"resumed from step {step} (best val {best:.4f})")

    vram = torch.cuda.get_device_properties(device).total_memory / 2**30 if device.type == "cuda" else 0.0
    warned_spill = False

    def lr_at(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        prog = (s - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    model.train()
    t0, tok_count = time.time(), 0
    while step < total_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss_sum = 0.0
        for _ in range(accum):
            x, y, mask = next_batch()
            x, y = x.to(device), y.to(device)
            mask = mask.to(device) if mask is not None else None
            with amp_ctx(device):
                loss = model(x, attention_mask=mask, labels=y)[1] / accum
            scaler.scale(loss).backward()
            loss_sum += loss.item()
            tok_count += x.numel()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % log_every == 0:
            dtm = time.time() - t0
            mem = ""
            if device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(device) / 2**30
                held = torch.cuda.max_memory_reserved(device) / 2**30
                mem = f" peak {peak:.1f} GB (reserved {held:.1f} of {vram:.1f})"
                if held > vram - 0.3 and not warned_spill:
                    warned_spill = True
                    print("WARNING: PyTorch holds about as much memory as the GPU has. On Windows the driver may be "
                          "spilling into system RAM (shared GPU memory); if tok/s drops sharply, use --optim adamw8bit "
                          "or a smaller --block-size / --preset.", flush=True)
            print(f"step {step}/{total_steps} loss {loss_sum:.4f} lr {lr_at(step):.2e} gnorm {float(gn):.2f} "
                  f"{tok_count / dtm:,.0f} tok/s{mem}", flush=True)
            t0, tok_count = time.time(), 0

        if step % eval_every == 0 or step == total_steps:
            model.eval()
            with torch.no_grad():
                val = evaluate()
            model.train()
            improved = val < best
            print(f"[eval] step {step} val_loss {val:.4f} ppl {math.exp(min(val, 20)):.2f}"
                  f"{'  * best' if improved else ''}", flush=True)
            if improved:
                best, bad = val, 0
                save_model(model, tok, out_dir / "best")
            else:
                bad += 1
            n_evals += 1
            stop = bool(patience) and bad >= patience
            if n_evals % save_last_every == 0 or step == total_steps or stop:
                save_model(model, tok, out_dir / "last")
                torch.save({"opt": opt.state_dict(), "optim": optim, "step": step, "best": best, "bad": bad}, state_path)
            if stop:
                print(f"early stop: no val improvement in {patience} evals")
                break
            t0, tok_count = time.time(), 0
    print(f"done. best val_loss {best:.4f} -> {out_dir / 'best'}")


# --------------------------------------------------------------------------- commands
def cmd_info(a):
    tok_path = Path(a.work) / "data" / "tokenizer"
    vocab = len(load_tokenizer(tok_path)) if tok_path.exists() else a.vocab_size

    class _T:
        def __len__(self):
            return vocab

        def convert_tokens_to_ids(self, _):
            return 0

    print(f"vocab {vocab}  block {a.block_size}  batch {a.batch_size}  (estimated GB for training)")
    print(f"{'preset':8} {'params':>9} {'AdamW':>9} {'AdamW8bit':>10}")
    for name in PRESETS:
        cfg = build_config(name, _T(), a.block_size)
        n, g1 = estimate_train_gb(cfg, a.batch_size, a.block_size, "adamw")
        _, g2 = estimate_train_gb(cfg, a.batch_size, a.block_size, "adamw8bit")
        print(f"{name:8} {n / 1e6:8.1f}M {g1:8.1f}G {g2:9.1f}G")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"this GPU: {props.name}, {props.total_memory / 2**30:.1f} GB, bitsandbytes: {'yes' if have_bnb() else 'no'}")


def cmd_prepare(a):
    work = Path(a.work)
    data = work / "data"
    data.mkdir(parents=True, exist_ok=True)
    epub = Path(a.epub)
    if epub.is_dir():
        found = sorted(epub.glob("*.epub"))
        if not found:
            sys.exit(f"no .epub in {epub}")
        epub = found[0]
    print(f"reading {epub.name}")
    chapters = read_epub(epub)

    # pretraining corpus, one JSON object per chapter; train.bin / val.bin are tokenised from this file
    write_jsonl(data / "pretrain.jsonl",
                [{"title": c["title"], "text": c["title"] + "\n" + "\n".join(c["paras"])} for c in chapters])
    docs = read_jsonl(data / "pretrain.jsonl")
    n_chars = sum(len(d["text"]) for d in docs)
    print(f"pretrain.jsonl: {len(docs)} documents, {n_chars:,} chars")

    tok = train_tokenizer([d["text"] for d in docs], a.vocab_size, data / "tokenizer")
    assert len(tok) <= 65535, "train.bin stores uint16 token ids; use --vocab-size <= 65535"
    eot = tok.convert_tokens_to_ids(EOT)
    ids = []
    for d in docs:
        ids += tok(d["text"], add_special_tokens=False)["input_ids"] + [eot]
    arr = np.array(ids, dtype=np.uint16)
    seg = 1024
    train_parts, val_parts = [], []
    for k, s in enumerate(range(0, len(arr), seg)):
        (val_parts if k % 20 == 19 else train_parts).append(arr[s:s + seg])
    train, val = np.concatenate(train_parts), np.concatenate(val_parts)
    train.tofile(data / "train.bin")
    val.tofile(data / "val.bin")
    print(f"vocab {len(tok)}, tokens: train {len(train):,} val {len(val):,} ({len(arr) / n_chars:.2f} tok/char)")

    rng = random.Random(a.seed)
    identity = [chat_row(q, r) for q, r in IDENTITY]
    auto = build_auto_sft(chapters, a.sft_samples, rng)
    write_jsonl(data / "sft_auto.jsonl", identity + auto)
    print(f"sft_auto.jsonl: {len(identity) + len(auto)} dialogues")

    custom_path = data / "sft_custom.jsonl"
    if not custom_path.exists():
        custom_path.write_text("", encoding="utf-8")
    custom = []
    for p in [custom_path] + [Path(x) for x in (a.extra or []) if Path(x).resolve() != custom_path.resolve()]:
        got = read_dialogues(p)
        print(f"{p.name}: {len(got)} dialogues")
        custom += got

    # validation rows come only from the auto data, so repeated identity/custom rows never appear in both sets
    rng.shuffle(auto)
    n_val = max(8, len(auto) // 20)
    val_rows = auto[:n_val]
    train_rows = auto[n_val:] + identity * a.identity_repeat + custom * a.custom_repeat
    rng.shuffle(train_rows)
    write_jsonl(data / "sft_train.jsonl", train_rows)
    write_jsonl(data / "sft_val.jsonl", val_rows)
    print(f"sft rows: train {len(train_rows)}, val {n_val}")

    # loss masking tokenises segment by segment; it must produce exactly the ids of the public chat template
    for r in custom + identity + train_rows[:200] + val_rows[:50]:
        got_ids, _ = encode_chat(tok, r["messages"])
        ref = tok(tok.apply_chat_template(r["messages"], tokenize=False), add_special_tokens=False)["input_ids"]
        assert got_ids == ref, f"masked encoding differs from apply_chat_template for: {r['messages'][0]['content'][:40]}"
    print("chat template check OK")


def cmd_pretrain(a):
    work = Path(a.work)
    data = work / "data"
    tok = load_tokenizer(data / "tokenizer")
    device = get_device(a.device)
    p = PRESETS[a.preset]
    out = work / "ckpt" / "pretrain"
    block = a.block_size
    batch = a.batch_size or p["batch"]
    accum = a.accum or p["accum"]
    lr = a.lr or p["lr"]

    if a.resume and (out / "last" / "config.json").exists():
        model = load_model(out / "last", device, attn=a.attn)
    else:
        torch.manual_seed(a.seed)
        # max_position_embeddings = the context actually trained, so sft/chat/generate never go beyond it
        cfg = build_config(a.preset, tok, block)
        model = LlamaForCausalLM(cfg).to(device).set_attention(a.attn)
    if block > model.config.max_position_embeddings:
        sys.exit(f"--block-size {block} exceeds the checkpoint's context {model.config.max_position_embeddings}")
    optim = resolve_optim(a.optim, model.config, batch, block, device)
    n, gb = estimate_train_gb(model.config, batch, block, optim)
    print(f"preset {a.preset}: {n / 1e6:.1f}M params, optimizer {optim}, est. train memory {gb:.1f} GB "
          f"(batch {batch} x accum {accum} x block {block})")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory / 2**30
        if gb > total * 0.95:
            print(f"WARNING: estimate exceeds this GPU ({total:.1f} GB); use --optim adamw8bit, lower --block-size, or pick a smaller --preset")
    if a.grad_ckpt:
        enable_ckpt(model)

    train = np.fromfile(data / "train.bin", dtype=np.uint16)
    val = np.fromfile(data / "val.bin", dtype=np.uint16)
    assert len(val) > block + 1, "val set shorter than one block; lower --block-size"
    rng = np.random.default_rng(a.seed)

    def next_batch():
        ix = rng.integers(0, len(train) - block - 1, size=batch)
        x = torch.from_numpy(np.stack([train[i:i + block] for i in ix]).astype(np.int64))
        return x, x.clone(), None

    def evaluate():
        starts = list(range(0, len(val) - block, block))[:64]
        tot, cnt = 0.0, 0
        for s in range(0, len(starts), batch):
            x = torch.from_numpy(np.stack([val[i:i + block] for i in starts[s:s + batch]]).astype(np.int64)).to(device)
            with amp_ctx(device):
                loss = model(x, labels=x)[1]
            tot += loss.item() * x.numel()
            cnt += x.numel()
        return tot / cnt

    steps = a.steps or max(1, int(a.epochs * len(train) / (batch * accum * block)))
    print(f"{len(train):,} train tokens, {steps} steps (~{steps * batch * accum * block / len(train):.1f} epochs)")
    run_training(model, tok, device, next_batch=next_batch, evaluate=evaluate, total_steps=steps, lr=lr,
                 warmup=min(a.warmup, steps // 5 + 1), weight_decay=a.weight_decay, accum=accum,
                 eval_every=a.eval_every, patience=a.patience, out_dir=out, resume=a.resume, optim=optim,
                 save_last_every=a.save_last_every)


def cmd_sft(a):
    work = Path(a.work)
    data = work / "data"
    device = get_device(a.device)
    init = Path(a.init) if a.init else work / "ckpt" / "pretrain" / "best"
    out = work / "ckpt" / "sft"
    tok = load_tokenizer(init)
    model = load_model(out / "last" if (a.resume and (out / "last" / "config.json").exists()) else init, device,
                       attn=a.attn)
    if a.grad_ckpt:
        enable_ckpt(model)
    max_len = min(a.max_len, model.config.max_position_embeddings)
    pad = tok.pad_token_id

    def load(path):
        ex = [encode_chat(tok, r["messages"]) for r in read_jsonl(path)]
        kept = [e for e in ex if len(e[0]) <= max_len and any(l != -100 for l in e[1])]
        print(f"{Path(path).name}: {len(kept)}/{len(ex)} examples kept (max_len {max_len})")
        return kept

    train, val = load(data / "sft_train.jsonl"), load(data / "sft_val.jsonl")
    rng = random.Random(a.seed)

    def collate(items):
        m = max(len(i) for i, _ in items)
        x = torch.full((len(items), m), pad, dtype=torch.long)
        y = torch.full((len(items), m), -100, dtype=torch.long)
        att = torch.zeros((len(items), m), dtype=torch.long)
        for k, (i, l) in enumerate(items):
            x[k, :len(i)] = torch.tensor(i)
            y[k, :len(l)] = torch.tensor(l)
            att[k, :len(i)] = 1
        return x, y, att

    queue = []

    def next_batch():
        nonlocal queue
        if len(queue) < a.batch_size:
            order = train[:]
            rng.shuffle(order)
            queue += order
        items, queue = queue[:a.batch_size], queue[a.batch_size:]
        return collate(items)

    def evaluate():
        tot, cnt = 0.0, 0
        for s in range(0, len(val), a.batch_size):
            x, y, att = collate(val[s:s + a.batch_size])
            x, y, att = x.to(device), y.to(device), att.to(device)
            with amp_ctx(device):
                loss = model(x, attention_mask=att, labels=y)[1]
            n = int((y[:, 1:] != -100).sum())
            tot += loss.item() * n
            cnt += n
        return tot / max(1, cnt)

    per_epoch = max(1, len(train) // (a.batch_size * a.accum))
    steps = a.steps or per_epoch * a.epochs
    optim = resolve_optim(a.optim, model.config, a.batch_size, max_len, device)
    print(f"{len(train)} sft examples, {per_epoch} steps/epoch, {steps} steps, optimizer {optim}")
    run_training(model, tok, device, next_batch=next_batch, evaluate=evaluate, total_steps=steps, lr=a.lr,
                 warmup=min(20, steps // 5 + 1), weight_decay=a.weight_decay, accum=a.accum,
                 eval_every=a.eval_every or per_epoch, patience=a.patience, out_dir=out, resume=a.resume,
                 optim=optim, save_last_every=2, log_every=max(1, min(10, per_epoch)))


def resolve_model(a, prefer):
    """prefer: 'sft' for chat, 'pretrain' for raw continuation; falls back to the other stage."""
    if a.model:
        return Path(a.model)
    work = Path(a.work)
    order = ["sft", "pretrain"] if prefer == "sft" else ["pretrain", "sft"]
    for stage in order:
        p = work / "ckpt" / stage / "best"
        if (p / "config.json").exists():
            return p
    sys.exit("no trained model found; run pretrain first or pass --model")


def load_for_inference(a, prefer):
    device = get_device(a.device)
    path = resolve_model(a, prefer)
    tok = load_tokenizer(path)
    # same 16-bit type as training: a bf16-trained model can overflow in fp16
    model = load_model(path, device, amp_dtype(device) or torch.float32, a.attn).eval()
    print(f"loaded {path} (context {model.config.max_position_embeddings} tokens)", file=sys.stderr)
    return tok, model, device


def sample_kwargs(a, max_new):
    """temperature 0 = greedy; otherwise sample after repetition penalty -> temperature -> top-k -> top-p."""
    return dict(max_new_tokens=max_new, repetition_penalty=a.repeat_penalty, temperature=a.temperature,
                top_k=a.top_k, top_p=a.top_p)


class Streamer:
    """
    Prints text while tokens are generated. A byte-level BPE token can end in the middle of a multi-byte character
    (decoded as U+FFFD), so the whole reply is decoded again after every token and only the finished part is printed.
    """

    def __init__(self, tok):
        self.tok, self.ids, self.shown = tok, [], 0

    def __call__(self, token_id):
        self.ids.append(token_id)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if not text.endswith("\ufffd"):
            print(text[self.shown:], end="", flush=True)
            self.shown = len(text)

    def finish(self):
        print(self.tok.decode(self.ids, skip_special_tokens=True)[self.shown:], end="", flush=True)


def cmd_generate(a):
    tok, model, device = load_for_inference(a, "pretrain")
    max_pos = model.config.max_position_embeddings
    max_new = min(a.max_new, max_pos // 2)
    ids = tok(a.prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][:, -(max_pos - max_new):].to(device)
    print(a.prompt, end="", flush=True)
    stop = [tok.convert_tokens_to_ids(EOT), tok.convert_tokens_to_ids(IM_END)]
    streamer = Streamer(tok)
    model.generate(ids, eos_token_id=stop, on_token=streamer, **sample_kwargs(a, max_new))
    streamer.finish()
    print()


def cmd_chat(a):
    tok, model, device = load_for_inference(a, "sft")
    system = a.system
    history = []
    max_pos = model.config.max_position_embeddings
    max_new = min(a.max_new, max_pos // 2)
    budget = max_pos - max_new
    print("Meteor chat. /reset clears history, /system <text> sets the system prompt, /exit quits.")
    while True:
        try:
            user = input("\nuser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = []
            print("(history cleared)")
            continue
        if user.startswith("/system"):
            system = user[len("/system"):].strip() or DEFAULT_SYSTEM
            history = []
            print("(system prompt set, history cleared)")
            continue
        history.append({"role": "user", "content": user})
        while True:
            msgs = ([{"role": "system", "content": system}] if system else []) + history
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if ids.shape[1] <= budget or len(history) <= 1:
                break
            history = history[2:]
        if ids.shape[1] > budget:
            print(f"(message too long: {ids.shape[1]} tokens, limit {budget}; please shorten it)")
            history.pop()
            continue
        print("assistant> ", end="", flush=True)
        streamer = Streamer(tok)
        new = model.generate(ids.to(device), eos_token_id=tok.convert_tokens_to_ids(IM_END), on_token=streamer,
                             **sample_kwargs(a, max_new))
        streamer.finish()
        print()
        reply = tok.decode(new, skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": reply})


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=str(HERE), help="project root; data/ and ckpt/ live under it")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--attn", choices=ATTN_IMPLS, default="sdpa",
                    help="attention implementation (same math): sdpa = fused PyTorch kernel, "
                         "manual = the step-by-step version in model.py (slower, more memory)")
    ap.add_argument("--seed", type=int, default=1234)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="parameter count and estimated training memory per preset")
    s.add_argument("--block-size", type=int, default=1024)
    s.add_argument("--batch-size", type=int, default=1)
    s.add_argument("--vocab-size", type=int, default=8192)
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("prepare", help="parse epub, train tokenizer, build pretrain/sft data")
    s.add_argument("--epub", default=str(HERE / "novel"), help="epub file or a folder containing one")
    s.add_argument("--vocab-size", type=int, default=8192)
    s.add_argument("--sft-samples", type=int, default=3000)
    s.add_argument("--identity-repeat", type=int, default=10, help="repeat the built-in self-introduction pairs N times")
    s.add_argument("--custom-repeat", type=int, default=5, help="repeat hand-written dialogues N times")
    s.add_argument("--extra", nargs="*", help="extra dialogue .jsonl files; data/sft_custom.jsonl is always read")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("pretrain", help="next-token pretraining on the novel")
    s.add_argument("--preset", choices=PRESETS, default="b082")
    s.add_argument("--optim", choices=OPTIMS, default="auto",
                   help="auto = fp32 AdamW if it fits in available VRAM, else 8-bit AdamW")
    s.add_argument("--epochs", type=float, default=20)
    s.add_argument("--steps", type=int, default=0)
    s.add_argument("--block-size", type=int, default=1024, help="context length; also the model's max context")
    s.add_argument("--batch-size", type=int, default=0)
    s.add_argument("--accum", type=int, default=0)
    s.add_argument("--lr", type=float, default=0)
    s.add_argument("--warmup", type=int, default=50)
    s.add_argument("--weight-decay", type=float, default=0.1)
    s.add_argument("--eval-every", type=int, default=25)
    s.add_argument("--save-last-every", type=int, default=4, help="write ckpt/last (+optimizer) every N evals; best is written whenever it improves")
    s.add_argument("--patience", type=int, default=6, help="stop after N evals without val improvement (0 = off)")
    s.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    s.add_argument("--resume", action="store_true")
    s.set_defaults(fn=cmd_pretrain)

    s = sub.add_parser("sft", help="chat fine-tuning; loss only on assistant replies")
    s.add_argument("--init", help="start from this checkpoint (default: pretrain/best)")
    s.add_argument("--optim", choices=OPTIMS, default="auto")
    s.add_argument("--epochs", type=int, default=3)
    s.add_argument("--steps", type=int, default=0)
    s.add_argument("--batch-size", type=int, default=2)
    s.add_argument("--accum", type=int, default=4)
    s.add_argument("--lr", type=float, default=5e-5)
    s.add_argument("--weight-decay", type=float, default=0.0)
    s.add_argument("--max-len", type=int, default=1024, help="capped at the model's trained context")
    s.add_argument("--eval-every", type=int, default=0, help="default: once per epoch")
    s.add_argument("--patience", type=int, default=2)
    s.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    s.add_argument("--resume", action="store_true")
    s.set_defaults(fn=cmd_sft)

    for name, fn, help_ in (("generate", cmd_generate, "raw text continuation (no chat template)"),
                            ("chat", cmd_chat, "interactive multi-turn chat")):
        s = sub.add_parser(name, help=help_)
        default_ckpt = "pretrain/best, else sft/best" if name == "generate" else "sft/best, else pretrain/best"
        s.add_argument("--model", help=f"checkpoint dir (default: ckpt/{default_ckpt})")
        s.add_argument("--max-new", type=int, default=300, help="capped at half the model's context")
        s.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
        s.add_argument("--top-k", type=int, default=40)
        s.add_argument("--top-p", type=float, default=0.9)
        s.add_argument("--repeat-penalty", type=float, default=1.1)
        if name == "generate":
            s.add_argument("--prompt", required=True)
        else:
            s.add_argument("--system", default=DEFAULT_SYSTEM)
        s.set_defaults(fn=fn)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
