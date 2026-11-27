# LearnTransformer

一份用来学习 Transformer 训练全流程的代码：在一本 epub 小说上，从零训练约 **0.82B 参数**（818M，32 层）的
Llama 架构语言模型，对话使用标准的 `system` / `user` / `assistant` 消息格式（ChatML）。
全部逻辑在一个文件 `meteor.py`（约 900 行）里：数据准备、分词器、预训练、对话微调、续写、交互式聊天。

保存的检查点是标准 Hugging Face 目录，`AutoModelForCausalLM.from_pretrained` 和
`tokenizer.apply_chat_template` 可以直接使用。

> 小说受版权保护，仓库里**不包含**小说和由它生成的数据。请把自己的 `.epub` 放进 `novel/`，再运行 `prepare`。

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
4. **模型**：`build_config`、`count_params`。模型本身不是自己写的，直接用 Hugging Face 的 `LlamaForCausalLM`，这里只配置参数。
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

### 第 4 步：推荐的外部资料

- Karpathy 的 **nanoGPT**（`train.py` 和 `model.py`）：和这份代码的训练循环几乎一一对应，最适合对照看。
- Karpathy 的视频 **"Let's build GPT"** 和 **"Let's build the GPT Tokenizer"**：分别讲模型和 BPE。
- Hugging Face 的 `modeling_llama.py`：想看模型内部（RoPE、RMSNorm、SwiGLU）时再读。
- 论文：*Attention Is All You Need*（Transformer），*LLaMA*（模型结构）。

### 读代码的小提示

- 先别管 `estimate_train_gb`、`resolve_optim`、`enable_ckpt` 这些显存相关的函数，它们是工程优化，不影响理解训练原理，最后再看。
- 遇到不懂的函数，直接在 Python 里 `print` 中间结果最快，比如 `print(tok.apply_chat_template(msgs, tokenize=False))`。

## 目录结构

```
LearnTransformer/
├── README.md
├── requirements.txt
├── meteor.py                     # 唯一的程序文件：info / prepare / pretrain / sft / generate / chat
├── novel/                        # 放你自己的 .epub（不在仓库里）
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

# 先把自己的 epub 放进 novel/
python meteor.py prepare       # 解析 epub、训练分词器、生成数据
python meteor.py info          # 各档位参数量与显存估算
python meteor.py pretrain      # 默认 b082（约 0.82B），上下文 1024
python meteor.py sft           # 对话微调（只对 assistant 回复计算 loss）
python meteor.py generate --prompt "黑猫正在奔跑著。"   # 续写（用预训练模型）
python meteor.py chat          # 交互式多轮对话（用 SFT 模型）
```

聊天中可用：`/reset` 清空历史，`/system <文本>` 设置系统提示，`/exit` 退出。

### 显存与优化器（0.82B，上下文 1024）

| 优化器 | 估算显存 |
|---|---|
| fp32 AdamW | 约 13.0 GB |
| 8-bit AdamW（bitsandbytes） | 约 8.5 GB |

`--optim auto`（默认）在启动时读取**当前实际可用的显存**（已扣掉桌面和其他程序占用）：
放得下就用 fp32 AdamW，放不下才改用 8-bit AdamW。也可以手动指定 `--optim adamw` / `--optim adamw8bit`。
训练是混合精度：Ampere 及以上显卡自动用 bf16 计算，更早的显卡用 fp16，权重和优化器状态保持 fp32。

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
