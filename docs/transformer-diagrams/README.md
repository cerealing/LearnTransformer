# Transformer 前向与反向计算图

这个教学模型有一层 Transformer、4 维隐藏状态和 5 个词元。前向图把上下文 B、A、D 的位置 0、1、2 分别映射到词表 ID 1、0、3，最后选中 D。

- [前向传播全图（2660 px 宽）](forward-bad-full.png)
- [01 · 交叉熵与 logits 梯度](backward-badc-01.png)
- [02 · 词表投影与最终 RMSNorm](backward-badc-02.png)
- [03 · SwiGLU 与第二次残差](backward-badc-03.png)
- [04 · 注意力加权和、Softmax 与掩码](backward-badc-04.png)
- [05 · Q·K 点积、共享 K/V 与逆 RoPE](backward-badc-05.png)
- [06 · Q/K/V 投影与第一道 RMSNorm](backward-badc-06.png)
- [07 · 共享嵌入表的两路梯度汇合](backward-badc-07.png)

反向示例对训练序列 B、A、D、C 计算前三个位置的损失。三个前缀分别是 B、BA、BAD，标签分别是 A、D、C，平均交叉熵约为 1.229427。反向图按顺序上下拼接时，接缝处的连线对齐。
