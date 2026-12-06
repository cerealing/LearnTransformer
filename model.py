#!/usr/bin/env python
"""
model.py：手写的 Llama 架构语言模型（decoder-only Transformer），只依赖 PyTorch。

数据流：
    token id [B, T]
      -> embed_tokens                                 词嵌入               [B, T, hidden]
      -> num_hidden_layers 个 DecoderLayer：
             x = x + Attention(RMSNorm(x))            因果自注意力（RoPE、GQA）
             x = x + MLP(RMSNorm(x))                  SwiGLU 前馈网络
      -> norm                                         最后一个 RMSNorm
      -> lm_head（与 embed_tokens 共享权重）         logits               [B, T, vocab]

类名、模块名、权重名和 config.json 字段都与 Hugging Face transformers 的 modeling_llama.py 一一对应：
这里保存的检查点可以直接用 transformers.AutoModelForCausalLM.from_pretrained 加载，
transformers 保存的 Llama 检查点（SiLU、无偏置、默认 RoPE）也能用本文件的 from_pretrained 加载。

    python model.py      # 自检：在小的随机模型上与 transformers.LlamaForCausalLM 逐项对比
"""
from __future__ import annotations

import dataclasses
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# 注意力的两种实现，数学上完全相同：
#   sdpa   = PyTorch 的 scaled_dot_product_attention（融合内核，更快、更省显存）
#   manual = Attention.forward 里逐步写出的 softmax(QKᵀ/√d)·V，便于阅读和打印中间结果
ATTN_IMPLS = ("sdpa", "manual")


# --------------------------------------------------------------------------- config
@dataclass
class LlamaConfig:
    vocab_size: int = 8192
    hidden_size: int = 512                    # 每个 token 向量（残差流）的维度
    intermediate_size: int = 1408             # MLP 中间层的维度
    num_hidden_layers: int = 12
    num_attention_heads: int = 8              # Q 的头数
    num_key_value_heads: int = 4              # K/V 的头数；每组 K/V 被 heads // kv_heads 个 Q 头共享（GQA）
    head_dim: int = 0                         # 0 表示 hidden_size // num_attention_heads
    max_position_embeddings: int = 1024       # 训练时的上下文长度，推理时不能超过它
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True          # lm_head 与 embed_tokens 共用同一个矩阵
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None

    def __post_init__(self):
        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")

    def to_hf_dict(self):
        """config.json 的内容，字段与 transformers.LlamaConfig 相同。"""
        d = dataclasses.asdict(self)
        d.update(architectures=["LlamaForCausalLM"], model_type="llama", hidden_act="silu",
                 attention_bias=False, attention_dropout=0.0, mlp_bias=False,
                 rope_parameters={"rope_type": "default", "rope_theta": self.rope_theta})
        return d

    @classmethod
    def from_hf_dict(cls, d):
        """读取 transformers 写出的 config.json（兼容 4.x 的 rope_theta 和 5.x 的 rope_parameters）。"""
        rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
        problems = []
        if d.get("model_type", "llama") != "llama":
            problems.append(f"model_type {d['model_type']!r}")
        if d.get("hidden_act", "silu") != "silu":
            problems.append(f"hidden_act {d['hidden_act']!r}")
        if d.get("attention_bias") or d.get("mlp_bias"):
            problems.append("bias in attention / MLP")
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            problems.append(f"rope scaling {rope}")
        if problems:
            raise ValueError("unsupported checkpoint: " + ", ".join(problems))
        names = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in d.items() if k in names and v is not None}
        kw["rope_theta"] = d.get("rope_theta") or rope.get("rope_theta") or 10000.0
        return cls(**kw)


# --------------------------------------------------------------------------- building blocks
class RMSNorm(nn.Module):
    """x / sqrt(mean(x²) + eps) * weight。比 LayerNorm 少了减均值和偏置；统计量用 fp32 计算。"""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_cos_sin(cfg, start, length, device, dtype):
    """
    RoPE（旋转位置编码）的 cos、sin 表，形状 [length, head_dim]，对应绝对位置 start .. start+length-1。
    每个头的向量分成 head_dim/2 对，第 i 对在位置 p 上旋转角度 p·θ_i，θ_i = rope_theta^(-2i/head_dim)：
    低维转得快（编码近距离），高维转得慢（编码远距离）。前后两半重复，与 rotate_half 的配对方式一致。
    """
    d = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, device=device, dtype=torch.int64).float() / d))
    pos = torch.arange(start, start + length, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]                     # [T, d/2]，在 fp32 下计算
    emb = torch.cat([freqs, freqs], dim=-1)                       # [T, d]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    """[x1, x2] -> [-x2, x1]：第 j 维与第 j + d/2 维组成一对。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """
    x: [B, heads, T, d]，cos/sin: [T, d]。对每一对 (a, b) 旋转角度 φ：(a·cosφ - b·sinφ, b·cosφ + a·sinφ)。
    Q、K 都按各自位置旋转后，内积 q·k 只取决于两者的相对距离。
    """
    return (x * cos + rotate_half(x) * sin).to(x.dtype)       # 混合精度下 cos 是 fp32，结果转回 x 的类型


def causal_mask(length, past, device):
    """
    [T, past+T] 的布尔矩阵，True 表示可以看到。第 i 个新 token 的绝对位置是 past+i，
    它只能看到绝对位置 ≤ past+i 的 key（包括 KV 缓存里的全部旧 token），看不到未来。
    """
    q = torch.arange(past, past + length, device=device)[:, None]
    k = torch.arange(past + length, device=device)[None, :]
    return k <= q


class KVCache:
    """
    推理时缓存每层已经算过的 K、V（RoPE 之后、GQA 复制之前，形状 [B, kv_heads, S, head_dim]）。
    生成新 token 时只需把它自己送进模型：它的 Q 与缓存中全部 K/V 做注意力，
    之前的 token 不用再算一遍。GQA 让缓存比 Q 的头数少 heads // kv_heads 倍。
    """

    def __init__(self, num_layers):
        self.k = [None] * num_layers
        self.v = [None] * num_layers

    def seq_len(self):
        return 0 if self.k[0] is None else self.k[0].shape[2]

    def update(self, layer, k, v):
        if self.k[layer] is not None:
            k = torch.cat([self.k[layer], k], dim=2)
            v = torch.cat([self.v[layer], v], dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v


class Attention(nn.Module):
    """多头因果自注意力 + GQA（分组查询注意力）+ RoPE。"""

    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads, self.n_kv, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.impl = "sdpa"

    def forward(self, x, cos, sin, mask, cache=None):
        B, T, _ = x.shape
        # 1. 线性投影，再拆成多个头：[B, T, heads*d] -> [B, heads, T, d]
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        # 2. 位置信息只通过旋转 Q、K 注入；V 不动
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # 3. 推理时把新的 K/V 接在缓存后面：S = 已缓存的长度 + T
        if cache is not None:
            k, v = cache.update(self.layer_idx, k, v)
        # 4. GQA：每组 K/V 复制给共享它的 Q 头，[B, kv, S, d] -> [B, heads, S, d]（第 h 个 Q 头用第 h // rep 组）
        rep = self.n_heads // self.n_kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        # 5. 缩放点积注意力：softmax(Q·Kᵀ / √d + 掩码)·V
        if self.impl == "manual":
            if mask is None:
                mask = causal_mask(T, 0, x.device)
            scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5       # [B, heads, T, S]：两两相关程度
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)  # 未来位置和 padding：权重变 0
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)  # 每一行加起来等于 1
            out = probs @ v                                                  # [B, heads, T, d]：按权重汇总 V
        else:
            # mask 为 None 表示从位置 0 开始的纯因果注意力，可以走 is_causal 的快速路径
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        # 6. 合并多个头，再做输出投影：[B, heads, T, d] -> [B, T, hidden]
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    """SwiGLU 前馈网络：down( silu(gate(x)) ⊙ up(x) )。gate 分支决定每个中间维度放行多少。"""

    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Pre-Norm 残差块：子层的输入先归一化，输出加回残差流 x。"""

    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, mask, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache)   # token 之间交换信息
        x = x + self.mlp(self.post_attention_layernorm(x))                       # 每个 token 各自加工
        return x


# --------------------------------------------------------------------------- model
class LlamaModel(nn.Module):
    """词嵌入 + 若干 DecoderLayer + 最终 RMSNorm，输出每个位置的隐藏向量 [B, T, hidden]。"""

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.gradient_checkpointing = False
        self.uncheckpointed_prefix_layers = 0

    def forward(self, input_ids, attention_mask=None, cache=None):
        B, T = input_ids.shape
        past = cache.seq_len() if cache is not None else 0
        if past + T > self.config.max_position_embeddings:
            raise ValueError(f"sequence length {past + T} exceeds the model's context "
                             f"{self.config.max_position_embeddings}")
        x = self.embed_tokens(input_ids)                                     # [B, T, hidden]
        cos, sin = rope_cos_sin(self.config, past, T, x.device, x.dtype)
        if attention_mask is None and past == 0:
            mask = None                                                       # 纯因果，各层自己处理
        else:
            mask = causal_mask(T, past, x.device)[None, None]                 # [1, 1, T, S]
            if attention_mask is not None:                                    # attention_mask: [B, S]，0 = padding
                mask = mask & attention_mask[:, None, None, :].bool()         # [B, 1, T, S]
        recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for index, layer in enumerate(self.layers):
            if recompute and index >= self.uncheckpointed_prefix_layers:
                # 只保存每层的输入，反向传播时重算层内的中间结果：用约 1/3 的额外计算换大量显存
                x = checkpoint(layer, x, cos, sin, mask, cache, use_reentrant=False)
            else:
                x = layer(x, cos, sin, mask, cache)
        return self.norm(x)


class LlamaForCausalLM(nn.Module):
    """LlamaModel + lm_head：把每个位置的隐藏向量映射成下一个 token 的 logits。"""

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = LlamaModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=self.config.initializer_range)

    def set_attention(self, impl):
        if impl not in ATTN_IMPLS:
            raise ValueError(f"attention must be one of {ATTN_IMPLS}")
        for m in self.modules():
            if isinstance(m, Attention):
                m.impl = impl
        return self

    def gradient_checkpointing_enable(self):
        self.model.gradient_checkpointing = True

    def forward(self, input_ids, attention_mask=None, labels=None, cache=None):
        """
        返回 (logits, loss)。logits[:, t] 是看完前 t+1 个 token 后对下一个 token 的预测，
        所以损失把 logits[:, :-1] 和 labels[:, 1:] 对齐（错开一位）；labels 为 -100 的位置不计损失。
        """
        logits = self.lm_head(self.model(input_ids, attention_mask, cache))     # [B, T, vocab]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, eos_token_id=None, temperature=0.0, top_k=0, top_p=1.0,
                 repetition_penalty=1.0, on_token=None):
        """
        自回归生成（batch 为 1）。先把整段 prompt 一次送入（prefill），之后每步只送入上一步生成的 1 个 token，
        之前所有位置的 K/V 从缓存里取。temperature <= 0 为贪心解码。
        input_ids: [1, T]；返回新生成的 token id 列表（遇到结束符时包含它）；on_token(id) 用于流式输出。
        """
        stop = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
        cache = KVCache(self.config.num_hidden_layers)
        seen, x, new = input_ids, input_ids, []
        for _ in range(max_new_tokens):
            logits, _ = self(x, cache=cache)
            scores = process_logits(logits[:, -1].float(), seen, temperature, top_k, top_p, repetition_penalty)
            if temperature > 0:
                nxt = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1)    # 按概率抽一个
            else:
                nxt = scores.argmax(dim=-1, keepdim=True)                          # 取概率最大的
            tid = int(nxt)
            new.append(tid)
            if on_token is not None:
                on_token(tid)
            if tid in stop:
                break
            seen = torch.cat([seen, nxt], dim=1)
            x = nxt
        return new

    def save_pretrained(self, path):
        """写出 config.json + model.safetensors，与 transformers 的 save_pretrained 格式相同。"""
        from safetensors.torch import save_file
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for old in [*path.glob("model-*-of-*.safetensors"), path / "model.safetensors.index.json"]:
            old.unlink(missing_ok=True)                    # 旧的分片文件会和新文件混在一起，先删掉
        (path / "config.json").write_text(json.dumps(self.config.to_hf_dict(), indent=2) + "\n", encoding="utf-8")
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        if self.config.tie_word_embeddings:
            state.pop("lm_head.weight", None)              # 与 embed_tokens 是同一份权重，只存一次
        save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})

    @classmethod
    def from_pretrained(cls, path, device="cpu", dtype=torch.float32):
        """读取本文件或 transformers 保存的检查点（单个 model.safetensors 或分片 + index.json）。"""
        from safetensors import safe_open
        path = Path(path)
        cfg = LlamaConfig.from_hf_dict(json.loads((path / "config.json").read_text(encoding="utf-8")))
        if (path / "model.safetensors").exists():
            files = [path / "model.safetensors"]
        elif (path / "model.safetensors.index.json").exists():
            index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
            files = [path / f for f in sorted(set(index["weight_map"].values()))]
        else:
            raise FileNotFoundError(f"{path}: no model.safetensors")
        state = {}
        for f in files:
            with safe_open(str(f), framework="pt") as sf:
                for k in sf.keys():
                    # copy=True：张量不再引用文件映射，Windows 上之后才能覆盖写同一个文件
                    state[k] = sf.get_tensor(k).to(dtype, copy=True)
        with torch.device("meta"):
            model = cls(cfg)                               # 只建结构：不分配内存，也不做随机初始化
        if cfg.tie_word_embeddings:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, strict=True, assign=True)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        return model.to(device)


# --------------------------------------------------------------------------- sampling
def process_logits(scores, seen, temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0):
    """
    采样前依次处理下一个 token 的 logits（顺序与 transformers 的 generate 相同）：
    重复惩罚 -> 温度 -> top-k -> top-p。scores: [B, vocab]（fp32），seen: [B, L] 已出现过的 token。
    temperature <= 0 表示贪心解码，只做重复惩罚。
    """
    if repetition_penalty != 1.0:
        s = torch.gather(scores, 1, seen)
        s = torch.where(s < 0, s * repetition_penalty, s / repetition_penalty)   # 出现过的 token 一律降低
        scores = scores.scatter(1, seen, s)
    if temperature <= 0:
        return scores
    scores = scores / temperature                                                # <1 更集中，>1 更分散
    if top_k > 0:
        kth = torch.topk(scores, min(top_k, scores.size(-1))).values[..., -1:]
        scores = scores.masked_fill(scores < kth, float("-inf"))                 # 只保留最高的 k 个
    if top_p < 1.0:
        sorted_scores, idx = torch.sort(scores, descending=False)
        cum = sorted_scores.softmax(dim=-1).cumsum(dim=-1)
        remove = cum <= 1 - top_p                                                # 去掉累计概率不到 1-p 的长尾
        remove[..., -1:] = False                                                 # 至少保留概率最高的一个
        scores = scores.masked_fill(remove.scatter(1, idx, remove), float("-inf"))
    return scores


# --------------------------------------------------------------------------- self-test
def _maxdiff(a, b):
    """最大绝对误差；-inf（被采样过滤掉的位置）必须出现在相同位置。"""
    a, b = a.detach().float(), b.detach().float()
    if a.shape != b.shape or not torch.equal(torch.isinf(a), torch.isinf(b)):
        return float("inf")
    finite = torch.isfinite(a)
    return (a[finite] - b[finite]).abs().max().item() if finite.any() else 0.0


def _self_test():
    """在小的随机模型上（CPU、fp32）与 transformers.LlamaForCausalLM 逐项对比。"""
    import gc
    import tempfile

    import transformers
    from transformers import (RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper,
                              TopPLogitsWarper)

    def hf_load(path):
        try:
            m = transformers.AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32,
                                                                  attn_implementation="eager")
        except TypeError:
            m = transformers.AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32,
                                                                  attn_implementation="eager")
        return m.eval()

    failed = []

    def check(name, diff, tol=1e-5):
        ok = diff <= tol
        if not ok:
            failed.append(name)
        print(f"{'OK  ' if ok else 'FAIL'}  {name:<56} max|diff| {diff:.1e}")

    torch.manual_seed(0)
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    root = Path(tmp.name)
    cfg = LlamaConfig(vocab_size=320, hidden_size=64, intermediate_size=176, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      bos_token_id=0, eos_token_id=1, pad_token_id=0)
    ours = LlamaForCausalLM(cfg).eval()
    ours.save_pretrained(root / "ours")
    hf = hf_load(root / "ours")
    print(f"torch {torch.__version__}, transformers {transformers.__version__}; reference: transformers "
          f"LlamaForCausalLM (eager) loaded from a checkpoint saved by model.py")

    n_ours, n_hf = (sum(p.numel() for p in m.parameters()) for m in (ours, hf))
    check(f"parameter count ({n_ours:,})", abs(n_ours - n_hf), tol=0)

    ids = torch.randint(2, cfg.vocab_size, (2, 24))
    att = torch.ones_like(ids)
    att[1, 17:] = 0                                        # 第二条的最后 7 个位置是右侧 padding
    ids[1, 17:] = cfg.pad_token_id
    labels = ids.masked_fill(att == 0, -100)
    labels[:, :6] = -100                                   # 像 SFT 一样，开头的提示部分不计损失
    valid = att.bool()

    with torch.no_grad():
        ref = hf(input_ids=ids[:1]).logits
        ref_pad = hf(input_ids=ids, attention_mask=att, labels=labels)
        for impl in ATTN_IMPLS:
            ours.set_attention(impl)
            check(f"[{impl}] logits", _maxdiff(ours(ids[:1])[0], ref))
            logits, loss = ours(ids, attention_mask=att, labels=labels)
            check(f"[{impl}] logits with padding mask", _maxdiff(logits[valid], ref_pad.logits[valid]))
            check(f"[{impl}] loss with -100 labels", abs(loss.item() - ref_pad.loss.item()))

    hf_params = dict(hf.named_parameters())
    for impl in ATTN_IMPLS:
        ours.set_attention(impl)
        ours.zero_grad()
        hf.zero_grad()
        ours(ids, attention_mask=att, labels=labels)[1].backward()
        hf(input_ids=ids, attention_mask=att, labels=labels).loss.backward()
        ours_params = dict(ours.named_parameters())
        diff = (max(_maxdiff(p.grad, hf_params[k].grad) for k, p in ours_params.items())
                if ours_params.keys() == hf_params.keys() else float("inf"))
        check(f"[{impl}] gradients of all {len(ours_params)} parameters", diff)

    ours.set_attention("sdpa")
    ours.zero_grad()
    ours(ids, attention_mask=att, labels=labels)[1].backward()
    plain = {k: p.grad.clone() for k, p in ours.named_parameters()}
    ours.train()
    ours.gradient_checkpointing_enable()
    ours.zero_grad()
    ours(ids, attention_mask=att, labels=labels)[1].backward()
    check("gradient checkpointing: same gradients",
          max(_maxdiff(p.grad, plain[k]) for k, p in ours.named_parameters()))
    ours.model.gradient_checkpointing = False
    ours.eval()

    with torch.no_grad():
        for impl in ATTN_IMPLS:
            ours.set_attention(impl)
            full = ours(ids[:1])[0]
            cache = KVCache(cfg.num_hidden_layers)
            parts = [ours(ids[:1, :8], cache=cache)[0], ours(ids[:1, 8:13], cache=cache)[0]]
            parts += [ours(ids[:1, t:t + 1], cache=cache)[0] for t in range(13, ids.size(1))]
            check(f"[{impl}] KV cache: prefill 8 + chunk 5 + 1/step == full", _maxdiff(torch.cat(parts, 1), full))

    scores = torch.randn(3, cfg.vocab_size) * 4
    seen = torch.randint(0, cfg.vocab_size, (3, 40))
    ref_scores = scores.clone()
    for proc in (RepetitionPenaltyLogitsProcessor(1.3), TemperatureLogitsWarper(0.7), TopKLogitsWarper(50),
                 TopPLogitsWarper(0.9)):
        ref_scores = proc(seen, ref_scores)
    got = process_logits(scores, seen, temperature=0.7, top_k=50, top_p=0.9, repetition_penalty=1.3)
    check("sampling filters == transformers logits processors", _maxdiff(got, ref_scores))

    prompt = ids[:1, :8]
    ours.set_attention("sdpa")
    got_ids = ours.generate(prompt, max_new_tokens=40, eos_token_id=cfg.eos_token_id, repetition_penalty=1.1)
    ref_ids = hf.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=40, do_sample=False,
                          repetition_penalty=1.1, eos_token_id=cfg.eos_token_id,
                          pad_token_id=cfg.pad_token_id)[0, prompt.size(1):].tolist()
    check(f"greedy generate == transformers generate ({len(got_ids)} tokens)",
          0.0 if got_ids == ref_ids else float("inf"))

    hf_cfg = transformers.LlamaConfig(vocab_size=320, hidden_size=96, intermediate_size=256, num_hidden_layers=2,
                                      num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=64,
                                      tie_word_embeddings=False, rope_theta=500000.0)
    hf2 = transformers.LlamaForCausalLM(hf_cfg).eval()
    hf2.save_pretrained(str(root / "hf"))
    ours2 = LlamaForCausalLM.from_pretrained(root / "hf")
    with torch.no_grad():
        check(f"load transformers checkpoint (untied, rope_theta {ours2.config.rope_theta:g})",
              _maxdiff(ours2(ids[:1])[0], hf2(input_ids=ids[:1]).logits))

    del hf, hf2
    gc.collect()
    tmp.cleanup()
    if failed:
        print(f"\n{len(failed)} check(s) FAILED")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    _self_test()
