# LearnTransformer

一份用来学习 Transformer 训练全流程的代码：在 EPUB 小说语料上，从零训练默认约 **0.82B 参数**（818M，32 层）的
Llama 架构语言模型，对话使用标准的 `system` / `user` / `assistant` 消息格式（ChatML）。
代码分成两个文件：
`model.py`（约 550 行，含注释和自检）是**手写的 Transformer**，只依赖 PyTorch；
`meteor.py`（约 950 行）是流程：数据准备、分词器、预训练、对话微调、续写、交互式聊天。

保存的检查点是标准 Hugging Face 目录（手写模型的权重名和 `config.json` 与 `transformers` 的 Llama 完全对应），
`AutoModelForCausalLM.from_pretrained` 和 `tokenizer.apply_chat_template` 可以直接使用。

## 计算图与训练检查点

- [Transformer 前向传播与反向传播计算图](docs/transformer-diagrams/)
- [算术模型检查点 · step-00187200](https://github.com/cerealing/LearnTransformer/releases/tag/b143-step-187200)（固定算术评估 200/200，第 187,200 步）
- [算术训练和评估代码](tools/arithmetic/)

## 学习顺序

建议先跑起来，再按数据流从头读到尾。

### 第 0 步：先跑起来再读代码（约 15 分钟）

1. `python meteor.py info`：看各档位的参数量和显存估算。
2. `python meteor.py prepare`：生成 `data/` 下的所有文件。
3. 打开这些文件，对着代码看数据长什么样：
   - `data/pretrain.jsonl`：预训练文本
   - `data/sft_auto.jsonl`：对话数据
   - `data/tokenizer/tokenizer_config.json`：特殊 token 和 `chat_template`
4. `python meteor.py pretrain --preset tiny --steps 60`，看 loss 怎么降。
5. `python meteor.py sft --steps 50`，再 `python meteor.py chat`，体验一遍完整流程。

### 第 1 步：先补的基础概念

| 概念 | 对应代码 | 一句话 |
|---|---|---|
| 分词（BPE） | `train_tokenizer` | 文字变成整数编号 |
| 下一个 token 预测 | `cmd_pretrain` 里的 `labels=x` | 输入和标签是同一串，库内部会错开一位算损失 |
| 自注意力、因果掩码 | `model.py` 的 `Attention`、`causal_mask` | 每个 token 只看自己和前面的 token，按相关程度汇总它们的 V |
| 位置编码（RoPE） | `rope_cos_sin`、`apply_rope` | 按位置旋转 Q、K，使注意力只依赖相对距离 |
| 分组查询注意力（GQA） | `Attention` 里的 `repeat_interleave` | 多个 Q 头共用一组 K/V，缩小 KV 缓存 |
| RMSNorm、残差、SwiGLU | `RMSNorm`、`DecoderLayer`、`MLP` | 稳定训练的归一化、直通的残差流、带门控的前馈网络 |
| KV 缓存 | `KVCache`、`generate` | 生成时每个新 token 只算自己，旧的 K/V 直接复用 |
| 对话模板 | `CHAT_TEMPLATE`、`render_segments` | 用特殊 token 标出谁在说话 |
| 损失掩码 | `encode_chat` 里的 `-100` | 只对 assistant 的回复算损失 |
| 混合精度 | `amp_dtype`、`amp_ctx`、`GradScaler` | 计算用 bf16/fp16，权重用 fp32 |
| 梯度累积 | `run_training` 里的 `accum` 循环 | 多个小批次凑成一个大批次 |
| 优化器状态 | `estimate_train_gb`、`make_optimizer` | 解释为什么每个参数要 16 字节 |

### 第 2 步：按这个顺序读代码（用函数名搜索，行号会变）

1. **文件开头的常量**：`EOT`、`IM_START`、`IM_END`、`CHAT_TEMPLATE`、`PRESETS`。先弄清有哪些特殊 token，以及每个档位的参数怎么定。
2. **`main()`**：看一遍有哪些子命令和参数，建立整体地图。
3. **数据流（`prepare` 做的事）**：
   - `read_epub`、`_ChapterParser`：epub 本质是 zip 里的 HTML
   - `train_tokenizer`：训练 BPE 分词器
   - `cmd_prepare`：分词后存成 `train.bin`、`val.bin`，并生成 SFT 数据
   - `build_auto_sft`、`read_dialogues`：对话数据怎么生成、怎么校验
4. **模型（`model.py`）**：先在 `meteor.py` 里看 `build_config`、`count_params`，再打开 `model.py`，从下往上、按数据流读：
   - `LlamaForCausalLM.forward`：token id → 词嵌入 → 若干层 → logits；损失为什么把 logits 和 labels 错开一位。
   - `DecoderLayer`：Pre-Norm 残差块，`x = x + 子层(RMSNorm(x))`，先注意力、再前馈。
   - `Attention.forward`：按编号 1–6 的注释读：线性投影拆头 → RoPE → KV 缓存 → GQA 复制 → `softmax(QKᵀ/√d)·V` → 合并头。
     `--attn manual` 走的就是这里逐步写出的版本，`--attn sdpa`（默认）用 PyTorch 融合内核，数学上完全相同。
   - `RMSNorm`、`MLP`（SwiGLU）、`rope_cos_sin` / `apply_rope`、`causal_mask`：各自只有几行。
   - `KVCache`、`generate`、`process_logits`：推理时的缓存、自回归循环和采样（重复惩罚 → 温度 → top-k → top-p）。
   - `python model.py`：自检，在小模型上与 `transformers.LlamaForCausalLM` 逐项对比（前向、损失、梯度、KV 缓存、采样、生成）。
5. **训练核心：`run_training`**。这是最值得精读的函数，依次看：
   - 优化器和参数分组（哪些参数不做权重衰减）
   - 学习率调度 `lr_at`（预热加余弦衰减）
   - 内层 `for _ in range(accum)`（前向、反向、累积）
   - `unscale_`、`clip_grad_norm_`、`step`（梯度裁剪和更新）
   - 评估、保存 `best`、早停、`--resume`
6. **两个训练入口**：`cmd_pretrain`（随机截取固定长度的块）和 `cmd_sft`（变长序列加 padding，`collate`）。对比着看它们怎么复用同一个 `run_training`。
7. **推理**：`load_for_inference`、`cmd_generate`、`cmd_chat`。重点看采样参数（`temperature`、`top_k`、`top_p`、`repetition_penalty`）和聊天历史的截断。

### 第 3 步：小实验（改一点，看结果）

1. 把 `--preset tiny` 的 `lr` 改成 0.1 和 1e-6，看 loss 曲线怎么变。
2. 去掉预热（`--warmup 1`），看前几步的梯度范数。
3. 在 `encode_chat` 里把 `-100` 去掉，让模型对所有 token 算损失，再对比 SFT 效果。
4. 用 `generate` 把 `--temperature` 分别设成 0、0.7、1.5，对比输出。
5. 把 `--vocab-size` 改成 2000 和 16000 重新 `prepare`，对比 token/字比例。
6. 在 `data/sft_custom.jsonl` 里写 20 条剧情问答，训练前后分别提问。
7. 在 `Attention.forward` 里把 `apply_rope` 那一行注释掉，重新训练 `tiny`，看 loss 和续写有什么变化。
8. 在 `Attention.forward` 的 `manual` 分支里去掉 `masked_fill`（让每个 token 能看到未来），并用 `--attn manual` 训练 `tiny`：
   loss 会骤降到接近 0，但生成时完全不能用：这就是因果掩码的作用。
9. 在 `generate` 里打印 `cache.seq_len()`，对比有无 KV 缓存时 `chat` 的速度；用 `--attn manual` 和 `--attn sdpa`
   各跑一次 `generate --temperature 0`，输出应当完全一致。
10. 在 `model.py` 里打印某一层的 `probs[0, 0]`（`manual` 分支），看第一个头每个 token 在“看”哪些位置。

### 第 4 步：推荐的外部资料

- Karpathy 的 **nanoGPT**（`train.py` 和 `model.py`）：和这份代码的训练循环几乎一一对应，最适合对照看。
- Karpathy 的视频 **"Let's build GPT"** 和 **"Let's build the GPT Tokenizer"**：分别讲模型和 BPE。
- Hugging Face 的 `modeling_llama.py`：`model.py` 里的类名和权重名与它一一对应，读完 `model.py` 后可以对照着看工业版多了哪些东西（多种注意力后端、RoPE 缩放、张量并行等）。
- 论文：*Attention Is All You Need*（Transformer），*LLaMA*（模型结构）。

### 读代码的小提示

- 先别管 `estimate_train_gb`、`resolve_optim`、`enable_ckpt` 这些显存相关的函数，它们是工程优化，不影响理解训练原理，最后再看。
- 读 `model.py` 时可以先用 `tiny` 档位，在 Python 里手动调一次 `LlamaForCausalLM(cfg)(ids)`，并在 `forward` 里打印每一步张量的 `.shape`。
- 遇到不懂的函数，直接在 Python 里 `print` 中间结果最快，比如 `print(tok.apply_chat_template(msgs, tokenize=False))`。

## 目录结构

```
LearnTransformer/
├── README.md
├── requirements.txt
├── model.py                      # 手写的 Llama 架构 Transformer（RMSNorm、RoPE、GQA、SwiGLU、KV 缓存、采样）；python model.py 自检
├── meteor.py                     # 流程：info / prepare / pretrain / sft / generate / chat
├── novel/                        # 放要纳入训练的 .epub 小说
├── data/                         # 训练数据，全部是 UTF-8 JSONL（每行一个 JSON 对象）
│   ├── pretrain.jsonl            # 预训练语料：{"title": ..., "text": ...}，每章一行      [prepare 生成]
│   ├── sft_auto.jsonl            # 自动生成的对话：{"messages": [...]}                     [prepare 生成]
│   ├── sft_custom.jsonl          # 你手写的对话，格式同上（prepare 时自动读取）           [你来写]
│   ├── sft_custom.example.jsonl  # 格式示例（不会被读取）
│   ├── sft_train.jsonl / sft_val.jsonl   # 最终送进 SFT 的数据（已混合、重复、打乱）     [prepare 生成]
│   ├── train.bin / val.bin       # pretrain.jsonl 分词后的 token（uint16）                 [prepare 生成]
│   └── tokenizer/                # 8192 词表的字节级 BPE 分词器，内置 chat_template        [prepare 生成]
└── ckpt/                         # 训练产物（运行后出现）
    ├── pretrain/{best,last}
    └── sft/{best,last}
```

## 运行（以 RTX 5080 16GB 为例）

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 把要纳入训练的 .epub 都放进 novel/
python meteor.py prepare       # 合并目录里的 EPUB，训练分词器，生成数据
python meteor.py info          # 各档位参数量与显存估算
python meteor.py pretrain      # 默认 b082（约 0.82B），上下文 1024
python meteor.py sft           # 对话微调（只对 assistant 回复计算 loss）
python meteor.py generate --prompt "黑猫正在奔跑著。"   # 续写（用预训练模型）
python meteor.py chat          # 交互式多轮对话（用 SFT 模型）
python model.py                # 可选：手写模型与 transformers 的逐项对比自检

# 注意力实现（全局参数，放在子命令之前）：默认 sdpa；manual 是 model.py 里逐步写出的版本，结果相同但更慢、更占显存
python meteor.py --attn manual generate --prompt "黑猫" --temperature 0
```

聊天中可用：`/reset` 清空历史，`/system <文本>` 设置系统提示，`/exit` 退出。

### 显存与优化器（0.82B，上下文 1024）

| 优化器 | 估算显存 |
|---|---|
| fp32 AdamW | 约 13.0 GB |
| 8-bit AdamW（bitsandbytes） | 约 8.5 GB |

`--optim auto`（默认）在启动时读取**当前实际可用的显存**（已扣掉桌面和其他程序占用）：
放得下就用 fp32 AdamW，放不下才改用 8-bit AdamW。也可以手动指定 `--optim adamw` / `--optim adamw8bit`。
混合精度训练会在 Ampere 及以上显卡上使用 bf16 计算，在更早的显卡上使用 fp16。权重和梯度保留 fp32，8-bit AdamW 会量化较大张量的优化器状态。

训练日志会显示 `peak`（实际分配）和 `reserved`（PyTorch 占用）。如果出现
“spilling into system RAM” 的警告并且 tok/s 明显下降，说明 Windows 驱动在用系统内存兜底，
这时请改用 `--optim adamw8bit`，或者降低 `--block-size`、换 `--preset max16`（717M）。

### 检查点

验证集 loss 变好时保存 `ckpt/*/best`；`last`（含优化器状态，可用 `--resume` 续训）每 4 次评估保存一次
（`--save-last-every`）。0.82B 每份权重约 3.3GB，`last` 加上优化器状态更大，请留足硬盘空间。
`--block-size` 就是模型的最大上下文，之后 SFT、续写和聊天都不会超过它。

## 档位

| preset | 参数量 | 说明 |
|---|---|---|
| tiny | 6.5M | 冒烟测试 |
| small | 40M | 任意显卡 |
| base | 189M | 6GB 显卡 |
| max16 | 717M | 16GB，宽裕 |
| b082 | 818M | 16GB，默认 |
| b145 | 1447M | 57 层，使用 8-bit AdamW |
| b147 | 1472M | 16GB 大模型档，使用 8-bit AdamW |

`b147` 的实测配置是 1024 token 上下文、单批量 1、梯度累积 1，并开启梯度检查点：

```powershell
python meteor.py pretrain --preset b147 --optim adamw8bit --block-size 1024 --batch-size 1 --accum 1
```

显存紧张时，可把 `--no-amp-weight-cache` 放在 `pretrain` 或 `sft` 前，关闭混合精度权重转换缓存。

## 添加预训练小说

把 `.epub` 放到 `novel/` 下。`python meteor.py prepare` 会读取目录这一层的全部 EPUB，再用合并后的小说训练分词器并生成预训练数据。也可以运行 `python meteor.py prepare --epub "D:/Books"` 指定目录，或传入一个 EPUB 文件只处理该文件。传入 `prepare --recursive` 可以同时读到子目录里的 EPUB。

加入新小说并重新运行 `prepare` 后，应从头训练模型，因为新分词器可能会改动 token ID。继续旧检查点时要使用与它匹配的分词器和训练数据。

## 添加对话训练数据

在 `data/sft_custom.jsonl` 里每行写一段对话，然后运行 `python meteor.py prepare`，再 `python meteor.py sft`：

```
{"messages": [{"role": "user", "content": "威廉是谁？"}, {"role": "assistant", "content": "……"}]}
{"messages": [{"role": "system", "content": "你是Meteor。"}, {"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好，我是Meteor。"}]}
{"prompt": "单轮简写", "response": "等价于一条 user 加一条 assistant"}
```

- 必须一行一个完整的 JSON 对象，不能换行；内容里的换行写成 `\n`。
- 至少一条 `user`，最后一条必须是 `assistant`；`system` 只能放在第一条。多轮对话里每条 assistant 回复都参与训练。
- 格式写错时，`prepare` 会报出文件名和行号。
- 手写数据默认重复 5 次（`--custom-repeat`）；更多文件可以用 `prepare --extra a.jsonl b.jsonl`。
- 验证集只从自动生成的数据里抽取，手写数据全部用于训练。

## 预期效果

小说只有约 35 万 token，远小于 0.8B 模型需要的数据量，模型会很快过拟合，所以训练带早停和最优检查点。
它能学到小说的文风、人名和对话格式；能回答的问题主要取决于 `sft_custom.jsonl` 里写了什么。
