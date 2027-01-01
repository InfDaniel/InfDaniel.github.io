---
title: "大模型神经网络架构的主要组成：跟着一个 Token 走一遍"
published: 2026-12-26
description: "沿着一个 token 在模型中的完整旅程，拆解大语言模型架构的核心组件——词嵌入、位置编码、自注意力、前馈网络、残差与归一化、输出层——分析各自的职责、参数开销与显存账本、精度与量化，并梳理 MoE、MLA、混合注意力等近两年的演进方向。"
image: ""
tags: [大模型, Transformer, 深度学习]
category: 学习笔记
draft: false
lang: zh
---


**目录**

- [一、全景：一个 Token 的旅程](#一全景一个-token-的旅程)
  - [为什么是 Decoder-only](#为什么是-decoder-only)
- [二、输入端：分词与词嵌入](#二输入端分词与词嵌入)
  - [分词器：神经网络的接口](#分词器神经网络的接口)
  - [词嵌入：从离散到连续](#词嵌入从离散到连续)
- [三、位置编码：告诉模型谁在谁前面](#三位置编码告诉模型谁在谁前面)
- [四、自注意力：token 之间唯一的信息通道](#四自注意力token-之间唯一的信息通道)
  - [缩放点积注意力与因果掩码](#缩放点积注意力与因果掩码)
  - [多头：同时进行多组检索](#多头同时进行多组检索)
  - [KV Cache：理解一切注意力变体的钥匙](#kv-cache理解一切注意力变体的钥匙)
  - [减少 KV：MQA、GQA、MLA](#减少-kvmqagqamla)
  - [少算一点：局部注意力、注意力汇与稀疏注意力](#少算一点局部注意力注意力汇与稀疏注意力)
- [五、前馈网络：模型的知识库](#五前馈网络模型的知识库)
  - [从 ReLU 到 SwiGLU](#从-relu-到-swiglu)
  - [FFN 在做什么：键值记忆](#ffn-在做什么键值记忆)
  - [MoE：把 FFN 做成稀疏的](#moe把-ffn-做成稀疏的)
- [六、残差连接与归一化：让上百层网络训练得动](#六残差连接与归一化让上百层网络训练得动)
  - [残差连接](#残差连接)
  - [Pre-Norm 还是 Post-Norm](#pre-norm-还是-post-norm)
  - [RMSNorm 与 QK-Norm](#rmsnorm-与-qk-norm)
- [七、输出层：回到词表](#七输出层回到词表)
- [八、参数都花在哪里：口径、显存、精度与量化](#八参数都花在哪里口径显存精度与量化)
  - [训练参数量与推理参数量](#训练参数量与推理参数量)
  - [训练与推理的显存账本](#训练与推理的显存账本)
  - [参数的精度与量化](#参数的精度与量化)
- [九、架构演进](#九架构演进)
  - [混合架构：线性注意力与 SSM 回归](#混合架构线性注意力与-ssm-回归)
  - [多 Token 预测（MTP）](#多-token-预测mtp)
  - [多模态：在同一副骨架上长出来的](#多模态在同一副骨架上长出来的)
- [十、总结](#十总结)
- [参考资料](#参考资料)

## 一、全景：一个 Token 的旅程

先看全貌。一句话版本的 LLM 是这样的：

```text
 text
   |
   v
 tokenizer --------> ids = [t1, t2, ..., tn]
   |
   v
 embedding --------> X in R^(n x d)
   |
   v
 .--------------------------------------------.
 |  Transformer Block  x L                    |
 |  .---------------------------------------. |
 |  |  self-attention   (+ residual, norm)  | |
 |  |  feed-forward     (+ residual, norm)  | |
 |  '---------------------------------------' |
 '--------------------------------------------'
   |
   v
 final norm -------> H in R^(n x d)
   |
   v
 LM head ----------> logits in R^(n x V)
   |
   v
 softmax ----------> P(next token)
```

用数学语言写出来只有一行：

$$
(t_1, \dots, t_n) \xrightarrow{\;E\;} X \xrightarrow{\;\text{Block}_1\;} \cdots \xrightarrow{\;\text{Block}_L\;} H \xrightarrow{\;\text{Norm},\; W_{\text{out}}\;} \text{logits} \in \mathbb{R}^{n \times V}
$$

整条流水线上反复出现几个符号，先在这里定义清楚：

| 符号 | 含义 | Llama 3 8B 的取值 |
| :--- | --- | ---: |
| $n$ | 序列长度（上下文长度） | 8,192 |
| $V$ | 词表大小 | 128,256 |
| $d$ | 隐藏维度，即残差流宽度 | 4,096 |
| $L$ | Transformer 块的层数 | 32 |
| $h$ | 查询（Query）头数 | 32 |
| $h_{kv}$ | 键值（KV）头数 | 8 |
| $d_{head}$ | 单个注意力头的维度 | 128 |
| $d_{ff}$ | FFN 的中间维度 | 14,336 |

后文统一把向量写成行向量：一条长度为 $n$ 的序列记作矩阵 $X \in \mathbb{R}^{n \times d}$，每一行是一个 token；权重矩阵按右乘书写，例如 $XW_Q$。这样每个操作的形状变化都能直接看出来。

其中最关键的是 $d$：从词嵌入到最后一层，每个 token 始终用一个 $d$ 维向量表示，所有层都在读写同一个向量空间。这个“宽度不变”的设计是后面理解残差连接的前提。

把流水线上的东西归归类，一个现代 LLM 可以拆成七个组成部分：

| # | 组件 | 一句话职责 | 可训练参数量 |
| :---: | --- | --- | --- |
| 1 | 分词器 | 文本与 token id 之间的互转 | 无 |
| 2 | 词嵌入 | 把 token id 变成向量 | $V \times d$ |
| 3 | 位置编码 | 注入先后顺序信息 | 通常无 |
| 4 | 自注意力 | 让不同位置的 token 交换信息 | 每层约 $2d\,h d_{head} + 2\,d\,h_{kv}d_{head}$ |
| 5 | 前馈网络 | 逐 token 的非线性变换，知识的主要存储处 | 每层 $3\,d\,d_{ff}$ |
| 6 | 残差连接 + 归一化 | 让上百层的网络训练得动 | 每个归一化层 $d$ 个 |
| 7 | 输出层 | 把向量投影回词表 | $V \times d$ |

其中 4、5、6 合在一起构成一个 **Transformer 块**，整个模型就是 $L$ 个这样的块首尾相接堆起来。用伪代码写，一个块只有三行：

```python
def block(x):
    x = x + attention(norm(x))   # token 之间交换信息
    x = x + ffn(norm(x))         # 逐 token 加工
    return x
```

下面按 token 经过的顺序逐个展开。

### 为什么是 Decoder-only

原始 Transformer 是为翻译设计的编码器—解码器结构：编码器双向地理解源句，解码器通过交叉注意力读取编码器的输出。GPT-1 证明了只留解码器、用“预测下一个词”做预训练也能学到通用表示，此后 decoder-only 成为绝对主流，原因大致有三：

1. **训练目标统一**：任何任务都能写成“给定前文，续写下文”，不需要为不同任务设计不同的输出头。
2. **训练信号稠密**：因果掩码让序列里每个位置都在预测自己的下一个 token，一次前向就得到 $n$ 个监督信号。
3. **生成高效**：因果结构保证历史 token 的中间结果可以缓存（即后文的 KV cache），每生成一个 token 只需计算它自己。

编码器—解码器并没有消失，只是长期退居翻译、语音识别这类输入输出天然分两段的任务。有意思的是，据 [Raschka 的架构图鉴](https://sebastianraschka.com/llm-architecture-gallery)，DeepSeek 2026 年的 V4.1-Flash 又以“因果编码器—解码器”的形态重新用起了这种结构：解码器的全局 KV 直接取自编码器的最终状态。

## 二、输入端：分词与词嵌入

### 分词器：神经网络的接口

神经网络只能处理数字，所以第一步是把文本切成 token 并映射为整数 id。现代 LLM 几乎清一色使用**字节级 BPE（Byte-Pair Encoding）**：从单个字节出发，反复合并语料里最高频的相邻符号对，直到词表达到预设大小。它的好处是不存在“未登录词”——再生僻的字、错别字、emoji 都能退化成字节序列来表示。

词表大小是这里最值得关注的架构参数，这些年一路膨胀：

| 模型 | GPT-2 | Llama 2 | Llama 3 / DeepSeek-V3 | Qwen 系列 | Gemma 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 词表大小 | 约 50K | 32K | 128K | 约 152K | 262K |

这是一个典型的权衡：

- **词表大**：同样的文本被切成的 token 更少，每个 token 携带的信息更多，生成同样内容所需的步数更少，对中文等非拉丁语言尤其友好。
- **词表小**：词嵌入和输出层更小，最后的 softmax 更便宜。

需要强调的是，分词器本身**没有可训练参数**，严格说不属于神经网络。但它决定了词表大小 $V$，进而决定了词嵌入和输出层的形状，所以通常和架构放在一起讨论。

### 词嵌入：从离散到连续

词嵌入是一张查找表 $E \in \mathbb{R}^{V \times d}$，第 $i$ 行就是 id 为 $i$ 的 token 的向量。id 为 $t$ 的 token 直接取出第 $t$ 行：

$$
x = E[t]
$$

取出的 $x$ 是一个 $d$ 维行向量；把 $n$ 个 token 的向量按行拼起来，就得到送进 Transformer 的 $X \in \mathbb{R}^{n \times d}$。

它是整个模型里唯一一处“离散遇到连续”的地方。Llama 3 8B 的词嵌入有 $128{,}256 \times 4{,}096 \approx 5.25$ 亿个参数，占全模型约 6.5%——对 8B 模型来说不算小，对更小的模型就更可观了，所以小模型常把它和输出层共享（见第七节）。

词嵌入本身只是给每个 token 一个静态的初始向量，它的方向没有人为设计的含义，语义结构（比如“国王 − 男人 + 女人 ≈ 女王”这类关系）完全是在训练中从共现统计里涌现出来的。真正把静态向量变成“理解了上下文”的向量，是后面 $L$ 层的工作。

## 三、位置编码：告诉模型谁在谁前面

注意力有一个容易忽视的性质：它对输入顺序是**等变的**。把输入的 token 打乱，输出只是同样地打乱，注意力本身分不出“我打你”和“你打我”。所以必须额外注入位置信息。

按“位置信息加在哪里”，做法可以分成三代：

1. **绝对位置编码**（2017–2019）：给每个位置预设或学习一个向量 $p_i$，直接加到词嵌入上。原始 Transformer 用固定的正弦函数，GPT-2 和 BERT 用可学习的位置向量。缺点是位置是“绝对”的，训练时没见过的长度无法外推。
2. **相对位置偏置**：T5、ALiBi 不修改输入，而是在注意力分数上加一个只与两个位置距离有关的偏置。
3. **旋转位置编码 RoPE**（2021 年提出，如今的事实标准）：不做加法，而是**按位置旋转**查询向量和键向量，让二者的内积天然只依赖相对位置。

RoPE 把每个头的 $d_{head}$ 维向量两两配对，第 $i$ 对在第 $m$ 个位置旋转角度 $m\theta_i$：

$$
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix}
=
\begin{pmatrix}
\cos m\theta_i & -\sin m\theta_i \\
\sin m\theta_i & \cos m\theta_i
\end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix},
\qquad \theta_i = \text{base}^{-2i/d_{head}}
$$

其中 $q, k \in \mathbb{R}^{d_{head}}$ 是单个头里的一个查询、键向量，$i = 0, \dots, d_{head}/2 - 1$ 是配对的下标。把上式里的 $2 \times 2$ 旋转块每个 $i$ 取一块、沿对角线拼起来，就得到分块对角矩阵 $R_m \in \mathbb{R}^{d_{head} \times d_{head}}$，于是整条公式等价于 $q' = R_m q$。键向量按它自己所在的位置 $m'$ 做同样的旋转，即 $k' = R_{m'} k$。旋转矩阵的性质保证 $\langle R_m q,\ R_{m'} k \rangle$ 只与角度差 $(m - m')\theta_i$ 有关，相对位置信息就这样被“编织”进了注意力计算。

RoPE 胜出的原因很实际：

- **不增加参数**，直接作用在每层注意力的 Q、K 上，与词嵌入解耦；
- 是**相对**位置，长度外推能力更好；
- 调节超参数 `rope_theta`（即 base）就能改变各频率分量的波长分布，从而支撑更长的上下文——Llama 2 的 base 是 10,000，Llama 3 提到 500,000，面向 128K 及更长上下文的模型普遍调到了几十万到上千万。

在预训练之后扩展上下文窗口时，主流做法也是只调整 RoPE 的频率（位置插值、NTK-aware 缩放、YaRN）再做少量继续训练。

> **并非所有层都需要位置编码**
>
> 因果掩码本身就隐含了“前面 / 后面”的信息，所以 decoder-only 模型即使完全不加位置编码也能学到顺序。SmolLM3 每四层留一层不带 RoPE；Kimi Linear 的全局注意力层同样不加位置编码。

## 四、自注意力：token 之间唯一的信息通道

这是 Transformer 名字的来源，也是最常被修改的组件。先讲清楚最基本的版本，再看它为什么被改。

### 缩放点积注意力与因果掩码

每个 token 的向量先经过三个投影矩阵，变成三种角色。设一层输入为 $X \in \mathbb{R}^{n \times d}$，则

$$
Q = XW_Q \in \mathbb{R}^{n \times h d_{head}},\qquad
K = XW_K \in \mathbb{R}^{n \times h_{kv} d_{head}},\qquad
V = XW_V \in \mathbb{R}^{n \times h_{kv} d_{head}}
$$

其中 $W_Q \in \mathbb{R}^{d \times h d_{head}}$，$W_K, W_V \in \mathbb{R}^{d \times h_{kv} d_{head}}$；MHA（多头注意力，下一小节）时 $h_{kv} = h$，GQA/MQA（后文会讲）时 $h_{kv} < h$。$h d_{head}$ 不一定要等于 $d$：Llama 3 这类常见配置恰好取 $h d_{head} = d$，但不少模型会独立设置 $d_{head}$，使 $h d_{head} > d$ 或 $< d$。把最后一维按头拆开，得到 $h$ 个 $Q_i \in \mathbb{R}^{n \times d_{head}}$ 和 $h_{kv}$ 组 $K_j, V_j \in \mathbb{R}^{n \times d_{head}}$：MHA 中两者一一对应，GQA 中多个查询头共享同一组 K、V（见下文）。

- **查询（Query）**：我在找什么信息；
- **键（Key）**：我能被怎样检索到；
- **值（Value）**：一旦被选中，我实际提供的内容。

然后用 Q 和 K 的点积给任意两个 token 的相关程度打分，归一化成权重后对 V 加权求和。先以 MHA 为例，对单个头 $i$ 写就是：

$$
A_i = \text{softmax}\!\left(\frac{Q_iK_i^{\top}}{\sqrt{d_{head}}} + M\right) \in \mathbb{R}^{n \times n},
\qquad
\text{head}_i = A_i V_i \in \mathbb{R}^{n \times d_{head}}
$$

其中 $M \in \mathbb{R}^{n \times n}$ 是**因果掩码**：把 $j > i$ 的位置（未来）设为 $-\infty$，softmax 之后权重为 0，保证位置 $i$ 的 token 只能看到自己和之前的 token。一个关键形状是 $Q_iK_i^\top$：第 $(p, q)$ 个元素正是位置 $p$ 的查询与位置 $q$ 的键的内积，所以打分矩阵是 $n \times n$ 的，每一行对应一个位置“该看谁”。

几个设计细节值得停一下：

- **为什么除以 $\sqrt{d_{head}}$**：维度较大时，随机向量的点积方差正比于维度，不缩放的话 softmax 会进入饱和区，梯度接近 0。
- **复杂度**：所有 Q、K 两两点积，单层计算量是 $O(n^2 d)$，还要存下 $n \times n$ 的注意力矩阵。这是 Transformer 在长上下文下一切效率问题的根源，后面几节的各种变体几乎都是冲着它来的。
- **唯一的信息通道**：FFN 是逐 token 独立计算的，位置 $i$ 的信息想传到位置 $j$，只能借助某一层的注意力。

### 多头：同时进行多组检索

一组 Q、K、V 只能产生一种加权平均，表达力有限。**多头注意力（MHA）** 把 $d$ 维向量切成 $h$ 份，每份 $d_{head} = d/h$ 维，各自独立做一遍注意力，再把结果拼起来过一个输出投影 $W_O$：

$$
\text{head}_i = \text{Attention}(XW_Q^i,\ XW_K^i,\ XW_V^i), \qquad
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O
$$

其中 $W_Q^i, W_K^i, W_V^i \in \mathbb{R}^{d \times d_{head}}$，在 MHA 中各头的投影拼起来就是前面的 $W_Q \in \mathbb{R}^{d \times h d_{head}}$、$W_K, W_V \in \mathbb{R}^{d \times h d_{head}}$；输出投影把拼接后的 $h d_{head}$ 维投回 $d$ 维，所以 $W_O \in \mathbb{R}^{h d_{head} \times d}$。不同的头可以关注不同类型的关系：有的盯着上一个 token，有的追踪括号配对，有的负责“前面出现过 A 就预测 B”这样的复制模式（即所谓归纳头，induction head）。在 MHA 里 $h_{kv} = h$，一层参数为 $4d\,h d_{head}$；GQA 只把 $W_K$、$W_V$ 的输出维度缩到 $h_{kv}d_{head}$，总参数变成 $2d\,h d_{head} + 2d\,h_{kv}d_{head}$。只有额外满足 $h d_{head} = d$ 时，才简化成常说的“四个 $d\times d$ 矩阵、合计 $4d^2$”（MHA）或 $2d^2 + 2d h_{kv} d_{head}$（GQA）。

把一次多头注意力按张量形状串起来，就是下表（以单个头为例）：

| 步骤 | 表达式 | 形状 |
| --- | --- | --- |
| 输入 | $X$ | $n \times d$ |
| 投影 | $Q = XW_Q$，$K = XW_K$，$V = XW_V$ | $n \times h d_{head}$，$n \times h_{kv} d_{head}$，$n \times h_{kv} d_{head}$ |
| 拆到每个头 | $Q_i$，$K_i$，$V_i$ | 均为 $n \times d_{head}$ |
| 打分 | $S_i = Q_iK_i^\top / \sqrt{d_{head}}$ | $n \times n$，第 $(p,q)$ 项是位置 $p$ 对位置 $q$ 的分数 |
| 掩码 + softmax | $A_i = \text{softmax}(S_i + M)$ | $n \times n$，每行和为 1 |
| 加权求和 | $O_i = A_iV_i$ | $n \times d_{head}$ |
| 拼接 + 输出投影 | $\text{Concat}(O_1, \dots, O_h)\,W_O$ | $n \times d$ |

在 GQA 中，第 $i$ 个查询头使用的不是独自的 $K_i, V_i$，而是它所属 KV 组的 $K_{g(i)}, V_{g(i)}$。以 Llama 3 8B 为例：$h = 32$、$h_{kv} = 8$、$d_{head} = 128$，每 4 个查询头共用 1 组 KV，于是 $W_Q$ 是 $4096 \times 4096$，$W_K, W_V$ 是 $4096 \times 1024$，$W_O$ 是 $4096 \times 4096$；单层输入 $X$ 是 $n \times 4096$，每个头的打分矩阵仍是 $n \times n$。

有意思的是，研究者很早就发现**很多头是冗余的**，推理时剪掉一部分头对性能影响不大。这为后面减少 KV 头埋下了伏笔。

### KV Cache：理解一切注意力变体的钥匙

**缓存里存的是什么。** 每一层都维护自己的一份缓存；只看其中任意一层，生成每个新 token 时，新 token 只需要用自己的查询去和历史位置做注意力，历史位置要反复被读取的只有它们的键和值。因此在每个 KV 头里，为每个已处理位置 $j$ 缓存 $k_j, v_j \in \mathbb{R}^{d_{head}}$。生成到第 $t$ 个位置时，这一层的缓存是

$$
K_{\le t},\ V_{\le t} \in \mathbb{R}^{t \times h_{kv} \times d_{head}}
$$

新 token 到来时，就在 $t$ 这一维上追加一行。与之相对，Q 不缓存——旧 token 的 Q 只服务于它们自己的输出，算完就不再需要；注意力权重也不缓存——它依赖当前 token 的 Q，换一个 Q 就全部作废；FFN 是逐位置计算的，没有跨 token 状态可缓存。MLA 更极端：它缓存的是每层每 token 的 512 维潜在向量加 64 维 RoPE 键，而不是完整的 K、V（见后文）。

**为什么可以缓存：把任意一层、位置 $j$ 的计算写出来。** 下面只看任意一层，省去层号。设这一层在位置 $j$ 的输入为 $x_j$，$W_Q, W_K, W_V$ 是该层的模型参数：

$$
q_j = x_j W_Q,\qquad k_j = x_j W_K,\qquad v_j = x_j W_V
$$

位置 $j$ 的注意力输出为

$$
o_j = \sum_{i \le j} \alpha_{ji} v_i,
\qquad
\alpha_{ji} = \frac{\exp\!\left(q_j k_i^\top / \sqrt{d_{head}}\right)}
{\sum_{i' \le j} \exp\!\left(q_j k_{i'}^\top / \sqrt{d_{head}}\right)}
$$

因果掩码让求和只覆盖 $i \le j$，所以 $o_j$ 只依赖前 $j$ 个位置。这一点对每一层都成立；若某一层的输入 $x_i$ 只依赖前 $i$ 个 token，那么 $o_i$、以及经过残差和 FFN 后的输出也只依赖前 $i$ 个 token，下一层的输入同样如此。逐层归纳，任意一层的 $k_i, v_i$ 都只由前 $i$ 个 token 决定，写入之后不会再被后面的 token 改变。

现在再看 $o_j$ 的式子：对位置 $j$ 的输出而言，依赖当前位置 $j$ 的量是它自己的 $q_j$（以及 $i=j$ 项中的 $k_j, v_j$）；而依赖前面位置的量，只有 $k_i, v_i$（$i < j$）。$k_i = x_i W_K$、$v_i = x_i W_V$ 只由位置 $i$ 自己的输入和模型参数决定，与当前位置 $j$ 无关。因此处理到位置 $j$ 时，前面 $i < j$ 的 $k_i, v_i$ 已经算好且不会再变；处理位置 $j+1$ 时还要用到的这些 $k_i, v_i$，和刚才完全相同。把这份与 $j$ 无关的公共部分存下来，就是 KV cache：每步只需为当前位置计算自己的 $q, k, v$，再把新的 $k, v$ 追加进去。

缓存也不是免费的：它随 $t$ 线性增长，而且每个生成步都要把整份缓存从显存读一遍，每条缓存却只参与很少的乘加，算术强度很低。于是长上下文生成时，瓶颈会从算力转向**显存容量和带宽**——缓存越大，能同时服务的请求越少，每步也越慢。这正是后面所有注意力变体要解决的问题。

**缓存有多大。** 对 MHA/GQA：

$$
\text{KV cache} = 2 \times L \times h_{kv} \times d_{head} \times n \times b_{kv}
$$

开头的 2 是 K 和 V 各一份，$n$ 是当前上下文长度，$b_{kv}$ 是每个元素的字节数。代入 Llama 3 8B（bf16，$b_{kv}=2$），每个 token 占 $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ 字节，即 128 KiB；8K 上下文要 1 GiB，128K 要 16 GiB——和 bf16 的 8B 权重（约 16 GB）一样大。注意这是**单个请求**的缓存，实际还要再乘并发请求数；MLA 等压缩方案按各自的结构另算。KV cache 不是模型参数，却和权重抢同一块显存，这就是长上下文推理的头号瓶颈。

**后面所有的注意力变体，本质上都在回答同一个问题：怎样少存一点 K、V，或者少算一些注意力。**

### 减少 KV：MQA、GQA、MLA

| 方案 | KV 头数 | 相对 MHA 的 KV cache | 代表模型 |
| --- | --- | --- | --- |
| MHA | $h$ | 1× | 原始 Transformer、BERT、GPT-2、Llama 2 7B/13B |
| MQA | 1 | $1/h$ | PaLM |
| GQA | $g$，介于二者之间（常见为 8） | $g/h$ | Llama 2 70B、Llama 3、Qwen、Mistral、Gemma |
| MLA | 不按“头”计 | 不到 2% | DeepSeek-V2/V3、Kimi K2、Mistral Large 3 |

- **MQA（多查询注意力，2019）**：所有查询头共用同一组 K、V，缓存直接缩到 $1/h$，但质量有明显损失。
- **GQA（分组查询注意力，2023）**：折中方案。把 $h$ 个查询头分成 $g$ 组，每组共用一组 K、V。Llama 3 所有尺寸都用 8 个 KV 头（405B 也是 8 个），缓存降到 MHA 的 $1/4$（8B）乃至 $1/16$（405B），质量几乎无损。它已经是今天稠密模型的默认选项。
- **MLA（多头潜在注意力，DeepSeek-V2，2024）**：换了一个思路。它不是让头之间共享，而是把所有头的 K、V **联合低秩压缩**成一个很小的潜在向量（DeepSeek-V3 里是 512 维），缓存里只存这个向量，需要时再通过上投影矩阵还原各头的 K、V。上投影矩阵在推理时可以吸收进 $W_Q$ 和 $W_O$，不增加计算。由于 RoPE 的旋转和位置有关、无法被吸收，MLA 额外给每个头配了一个带 RoPE 的共享小键向量来承载位置信息。最终每个 token 每层只缓存 $512 + 64 = 576$ 个数，而同样 128 个头、每头 128 维的 MHA 要 $2 \times 128 \times 128 = 32{,}768$ 个，不到原来的 2%。

把真实模型放在一起看更直观（数值来自 Raschka 的 LLM Architecture Gallery，bf16）：

| 模型 | 总参数 | 注意力方案 | 每 token 的 KV cache |
| --- | --- | --- | ---: |
| Llama 3 8B | 8B | 32 层 GQA（8 个 KV 头） | 128 KiB |
| DeepSeek-V3 | 671B（激活 37B） | 61 层 MLA | 68.6 KiB |
| Qwen3-Next-80B-A3B | 80B（激活 3B） | 3:1 混合（Gated DeltaNet + 门控注意力） | 24 KiB |
| Kimi Linear-48B-A3B | 48B（激活 3B） | 3:1 混合（KDA + MLA） | 7.9 KiB |
| DeepSeek-V4-Pro | 1.6T（激活 49B） | 61 层 CSA/HCA | 9.6 KiB |

参数量相差数十倍甚至上百倍，每个 token 的 KV cache 反而小了一个数量级——这是架构演进最直观的体现。

### 少算一点：局部注意力、注意力汇与稀疏注意力

- **滑动窗口注意力（SWA）**：每个 token 只看最近 $w$ 个 token。Mistral 7B（$w = 4096$）每层都滑窗；Gemma 2 改成一层局部、一层全局交替；Gemma 3 进一步变成 5 层局部配 1 层全局，窗口缩到 1024；gpt-oss 的窗口只有 128，局部与全局逐层交替。窗口层叠起来感受野会逐层扩大（$L$ 层窗口 $w$ 的堆叠理论上能看到约 $L \times w$ 个 token），所以只需少数全局层负责远距离直连，而只有全局层的 KV cache 会随上下文无限增长。
- **注意力汇（Attention Sink）**：StreamingLLM 发现，softmax 的权重总和必须为 1，注意力总得“花”在什么地方，而序列开头的几个 token 无论内容如何都会吸收大量注意力，相当于一个宣泄口；一旦把它们从窗口里挤掉，模型输出就崩了。gpt-oss 把这个现象做成了正式组件：每个头学习一个恒定的额外 logit，相当于一个永远可见、但不提供内容的虚拟 token，让滑窗注意力更稳定。
- **可训练的稀疏注意力**：更彻底的做法是让模型自己决定看哪里。DeepSeek-V3.2 提出的 **DSA** 用一个轻量的“闪电索引器”为当前 query 给所有历史 token 打分，只取分数最高的 2048 个做完整注意力，复杂度从 $O(n^2)$ 降到 $O(nk)$。DeepSeek-V4 更进一步：**CSA** 先把相邻的若干 KV 压缩成一个条目再做 top-k 选择，**HCA** 用高得多的压缩率提供一份粗糙的全局概览，两类层混合使用。按官方数字，在 1M 上下文下 DeepSeek-V4-Pro 单 token 解码的计算量是 V3.2 的 27%，KV cache 是 V3.2 的 10%。

## 五、前馈网络：模型的知识库

### 从 ReLU 到 SwiGLU

每个 Transformer 块里，注意力之后紧跟一个逐位置的前馈网络（FFN）。原始版本是两层线性夹一个 ReLU：

$$
\text{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2
$$

对单个 token，$x \in \mathbb{R}^{1 \times d}$，$W_1 \in \mathbb{R}^{d \times 4d}$，$W_2 \in \mathbb{R}^{4d \times d}$，中间结果是一行 $4d$ 维向量；对整段序列，把 $x$ 换成 $X \in \mathbb{R}^{n \times d}$，中间形状就是 $n \times 4d$，同一套矩阵对每一行独立作用。

现代模型几乎全部换成了**带门控的 GLU 变体**，最常见的是 SwiGLU：

$$
\text{FFN}(x) = \big(\underbrace{\text{Swish}(xW_1)}_{\text{门控分支}} \odot \underbrace{xW_3}_{\text{线性分支}}\big)\,W_2,
\qquad \text{Swish}(z) = z \cdot \sigma(z)
$$

其中 $\odot$ 表示逐元素相乘（Hadamard 积），$\sigma(z) = 1/(1 + e^{-z})$ 是 Sigmoid 函数（Swish 也常记作 SiLU）；$W_1, W_3 \in \mathbb{R}^{d \times d_{ff}}$（俗称 gate、up），$W_2 \in \mathbb{R}^{d_{ff} \times d}$（down）。对 $n$ 个 token，$XW_1$ 和 $XW_3$ 都是 $n \times d_{ff}$，按元素相乘后仍是 $n \times d_{ff}$，再乘 $W_2$ 回到 $n \times d$。为了与原版 $4d$ FFN 的参数量持平，$d_{ff}$ 常取 $\frac{8}{3}d \approx 2.67d$（实际模型会按实验结果调整，如 Llama 3 8B 取 14,336）。Gemma 系列用的是把 Swish 换成 GELU 的 GeGLU。

门控带来的是**乘性的、依赖输入的特征选择**：线性分支算出“有哪些特征”，门控分支逐维度决定“放多少通过”。经验上同样参数量下困惑度更低，代价只是多一个矩阵。

### FFN 在做什么：键值记忆

FFN 是逐 token 独立计算的——这是它和注意力最本质的区别。注意力负责在 token 之间**搬运**信息，FFN 负责对搬运来的信息做**加工和存储**。

机械可解释性研究（[Geva 等, 2021](https://arxiv.org/abs/2012.14913)）给出了一个很有说服力的图景：**FFN 的第一层是“键”，匹配输入中可检测的模式；第二层是“值”，决定往输出里注入哪些 token 的信息**。换句话说，FFN 就是一张巨大的键值记忆表，事实性知识主要存储在这里。[ROME](https://arxiv.org/abs/2202.05262) 等工作则从因果上进一步验证了这一点：直接修改中间层 FFN 的权重，就能改写模型记住的某个事实。这也解释了为什么 FFN 是参数大户（见第八节）：模型“知道什么”，大部分体现在 FFN 里。

### MoE：把 FFN 做成稀疏的

稠密 FFN 的问题是每个 token 都要过同一个 FFN，计算量随参数量线性增长。**专家混合（MoE）** 的思路是：准备 $N$ 个结构相同的 FFN（专家），但每个 token 只走其中少数几个。

$$
g(x) = \text{softmax}(xW_g) \in \mathbb{R}^{1 \times N},
\qquad W_g \in \mathbb{R}^{d \times N}
$$

$$
y = \sum_{i \in \text{TopK}(g(x))} g_i(x)\cdot E_i(x) \in \mathbb{R}^{1 \times d}
$$

其中 $x \in \mathbb{R}^{1 \times d}$ 是单个 token 的行向量，$g_i(x) \in \mathbb{R}$ 是第 $i$ 个专家的权重；每个专家 $E_i$ 就是一个与上面形状相同的 SwiGLU FFN：$W_{1,i}, W_{3,i} \in \mathbb{R}^{d \times d_{ff}}$，$W_{2,i} \in \mathbb{R}^{d_{ff} \times d}$，把 $1 \times d$ 变成 $1 \times d$。把流程和形状列出来：

| 步骤 | 单个 token | $n$ 个 token |
| --- | --- | --- |
| 输入 | $x: 1 \times d$ | $X: n \times d$ |
| 路由打分 | $xW_g: 1 \times N$ | $XW_g: n \times N$ |
| 路由权重 | $g(x) = \text{softmax}(xW_g): 1 \times N$ | 对每一行做 softmax |
| 取 top-k 并过专家 | 选出 $k$ 个 $E_i(x): 1 \times d$ | 每个 token 各自选 $k$ 个专家，各自得到 $1 \times d$ |
| 加权求和 | $y: 1 \times d$ | $Y: n \times d$ |

路由器和专家都对每个 token 独立作用；输出形状仍是 $n \times d$，与注意力子层的输出相同，可以直接加回残差流。注意力层保持稠密、共享，MoE 只替换 FFN。这样模型就有了两个规模：**总参数**（容量）和**激活参数**（每个 token 实际用到的计算量），二者解耦。

以 2026 年的前沿模型为例（总参数 / 激活参数）：

- DeepSeek-V4-Pro：1.6T / 49B（约 3.1%），384 个路由专家取前 6，加 1 个共享专家。
- Kimi K3.1 Pro：2.8T / 104B（约 3.7%），896 个专家取前 16，加 2 个共享专家，采用 LatentMoE。
- GLM-5.4：744B / 40B（约 5.4%），256 个专家取前 8，加 1 个共享专家；中间 28 层循环执行 2 次。
- MiniMax M4：2.74T / 66B（约 2.4%），384 个专家取前 4，加 1 个共享专家。
- Qwen3.5-397B-A17B：397B / 17B（约 4.3%），512 个专家取前 10，加 1 个共享专家；同系列 Qwen3.5-35B-A3B 为 35B / 3B、256 取前 8 + 1 共享。
- DeepSeek-V4.1-Flash：552B + 196B Engram，预填充 / 解码激活约 8B / 16B，结合稀疏 MoE 与因果编码器—解码器结构。

可以看到，前沿 MoE 的总参数已经进入万亿级，激活率多压在 2%–6%，专家数在 256–896 之间、top-k 在 4–16 之间。

几个设计要点：

1. **专家粒度**：指同一份 FFN 容量被切成多少专家、每个专家多宽（$d_e/d$）。细粒度（多而窄）组合多、专门化好，但路由与通信贵；粗粒度（宽而少激活）单专家强、硬件友好，但组合有限。如 Qwen3.5-397B-A17B 为 512 个 1024 维专家（top-10），MiniMax M4 为 5120 维专家（top-4）。
2. **共享专家**：保留 1–2 个始终激活的专家承载通用知识，让路由专家专注于专门化。
3. **负载均衡**：避免专家“有的挤爆、有的闲置”。常见手段是辅助损失、无辅助损失的可调偏置，以及部分层的哈希路由。
4. **代价**：全部专家常驻显存，专家并行带来大量 all-to-all 通信，微调时路由容易漂移；MoE 省计算，不省显存。

## 六、残差连接与归一化：让上百层网络训练得动

### 残差连接

每个子层的输出不是“替换”输入，而是“加”到输入上：

$$
x \leftarrow x + F(x)
$$

这个 2015 年来自 ResNet 的技巧，从 Transformer 诞生起就是标配。它之所以重要，是因为给梯度留了一条畅通无阻的**恒等路径**：求导时 $\partial\,(x + F(x)) / \partial x = 1 + F'(x)$，那个 $1$ 保证梯度不会在层层传递中消失；每个子层只需学习“在输入的基础上**修正**什么”，而不必从头重建整个表示。

```text
 x -----+----------------------------------------------(+)--> x_mid
        |                                               ^
        v                                               |
    [ Norm ] --> [ Self-Attention ] --------------------+

 x_mid -+----------------------------------------------(+)--> x_out
        |                                               ^
        v                                               |
    [ Norm ] --> [ FFN ] -------------------------------+
```

整个残差流上的张量形状始终是 $n \times d$：每个子层读入它、写出同样形状的结果，再逐元素相加；归一化也是沿最后一维（每个 token 的 $d$ 个分量）做的，不改变形状。

把 $L$ 层的更新全部展开，能得到一个更有用的视角——**残差流**。记 $h_j^{(l)} \in \mathbb{R}^d$ 为第 $l$ 层后位置 $j$ 的向量，则

$$
h_j^{(L)} = \underbrace{E[t_j]}_{\text{词嵌入}} + \sum_{l=1}^{L}\Big(a_j^{(l)} + m_j^{(l)}\Big)
$$

其中 $a_j^{(l)}$ 是第 $l$ 层注意力在位置 $j$ 写回的向量（各头输出拼接后乘 $W_O$），$m_j^{(l)}$ 是该层 FFN 在位置 $j$ 写回的向量，二者都是 $d$ 维。每个 token 在每一层都保留着同一个 $d$ 维“槽位”，子层不替换它，只是在上面做加法：

- **FFN** 只读位置 $j$ 自己的槽位，也只往这个槽位写回结果；
- **注意力**用位置 $j$ 的槽位生成查询，同时读取所有位置槽位生成的键和值，最后只往位置 $j$ 的槽位写回结果。

因此可以把残差流想成每个 token 各有一块的**公告板**：每层都从板上读取当前表示，把加工后的结果加回板上；位置之间的信息交换只能通过注意力“读别人的板、写自己的板”完成。层的堆叠不改变板的大小，只是不断累积写入的内容——这正是可解释性研究把模型拆成“各头/各 FFN 往残差流里写什么”的基础。

2026 年，这块“公告板”本身也被改造了。DeepSeek-V4 的 **mHC（流形约束超连接）** 把每个 token 的单一残差流扩成 $m$ 条并行流（DeepSeek-V4 取 $m=4$），记第 $l$ 层的 $m$ 条流为 $X_l \in \mathbb{R}^{m \times d}$，一层的前向写成

$$
X_{l+1} = H_l^{\text{res}} X_l + (H_l^{\text{post}})^{\top} F_l\!\left(H_l^{\text{pre}} X_l\right)
$$

其中 $H_l^{\text{pre}}, H_l^{\text{post}} \in \mathbb{R}^{1 \times m}$ 负责在 $m$ 条流和子层的一条 $d$ 维输入/输出之间做读写，$H_l^{\text{res}} \in \mathbb{R}^{m \times m}$ 负责流间混合；$m=1$ 时它退化为标准的 $x + F(x)$。$F_l$ 仍是普通的注意力或 FFN，输入输出仍是 $d$ 维，所以计算量基本不变。为避免多条流混合后信号随层数指数放大，mHC 只把跨层连乘的 $H_l^{\text{res}}$ 约束为双随机矩阵（非负、每行每列和为 1，用 Sinkhorn 迭代近似；DeepSeek-V4 取 20 次），使其谱范数不超过 1；$H^{\text{pre}}, H^{\text{post}}$ 则用 Sigmoid 做非负有界约束即可。代价是额外的混合计算和多条流占用的显存。

### Pre-Norm 还是 Post-Norm

归一化放在残差的里面还是外面，是训练稳定性的分水岭。

| | 写法 | 代表 | 特点 |
| --- | --- | --- | --- |
| Post-Norm | $x \leftarrow \text{Norm}(x + F(x))$ | 原始 Transformer、BERT | 表示更“干净”，但恒等路径被 Norm 打断，深了就训不动，必须 warmup |
| Pre-Norm | $x \leftarrow x + F(\text{Norm}(x))$ | GPT-2、Llama、Qwen | 恒等路径干净，训练稳定，对超参数宽容 |
| Sandwich | 子层前后各做一次 Norm | Gemma 2/3、OLMo 2 | 兼顾稳定性与表示质量 |

Pre-Norm 成为主流，代价是残差流本身的范数会随深度不断增长——子层的输出只加不归一，越往后每一层的相对贡献越小，网络的“有效深度”打了折扣。所以 Pre-Norm 模型在最后一层之后必须再补一个 Final Norm（通常也是 RMSNorm），把随深度增长的残差流范数压回合理尺度，让输出层的输入和 logits 保持稳定；即进入 LM head 前先算 $\text{logits} = \text{Norm}_{\text{final}}(h^{(L)})\,W_{\text{out}}$。它只在所有层结束后做一次，不参与层间残差路径，因此不同于每个块都做的 Post-Norm。

顺带一提，也有模型把注意力和 FFN 并行计算，写成 $x + \text{Attn}(\text{Norm}(x)) + \text{FFN}(\text{Norm}(x))$，少一次串行等待、利于提高吞吐，PaLM 和 Cohere 的 Command 系列用的就是这种并行块。

### RMSNorm 与 QK-Norm

LayerNorm 要先减均值、再除标准差，最后缩放平移（$\mu$ 和 $\sigma^2$ 分别是当前 token 的 $d$ 维向量的均值和方差，$\gamma, \beta \in \mathbb{R}^d$ 是可学习参数，$\odot$ 仍表示逐元素相乘）：

$$
\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

**RMSNorm** 把减均值和偏置都去掉，只用均方根做缩放：

$$
\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
$$

少一次规约（不用算均值）、省掉减均值这一步，也少一组偏置参数，更快，效果相当。Llama 之后的模型基本都用它。

**QK-Norm** 是针对注意力的专项稳定手段。Pre-Norm 结构里残差流的范数随训练增长，Q、K 向量跟着变大，注意力 logits 的幅度随之失控，softmax 要么塌缩到一个 token、要么被少数离群值主导，训练后期容易出尖峰。QK-Norm 在算点积之前，对每个头的 Q、K 各做一次（通常不带参数的）RMSNorm，把 logits 的幅度钉住。2026 年的前沿模型——Qwen3.5、Qwen4、DeepSeek-V4、MiniMax M3.1/M4——都采用了 QK-Norm 或等价的 Q/K 归一化；更早的 Gemma 3 也是用它取代了 Gemma 2 的 logits 软截断。

## 七、输出层：回到词表

最后一层的输出还是每个位置一个 $d$ 维向量（整段序列是 $n \times d$ 的矩阵），而我们要的是词表上的概率。输出层做两件事：

$$
\text{logits} = \text{Norm}(h^{(L)})\,W_{\text{out}}, \qquad
p = \text{softmax}(\text{logits}), \qquad W_{\text{out}} \in \mathbb{R}^{d \times V}
$$

这里 $h^{(L)} \in \mathbb{R}^{n \times d}$，乘完得到 $\text{logits} \in \mathbb{R}^{n \times V}$，softmax 对每一行（每个位置）的 $V$ 个分数做归一化。$W_{\text{out}}$ 叫 **LM head**，本质上是把隐藏向量和每个 token 的“表示”做内积，分数越高越可能是下一个 token。训练时 $n$ 行都要算交叉熵；自回归推理时只需要最后一个位置的下一 token 分布，所以 LM head 只算最后一行（$1 \times d$ 乘 $d \times V$，得到 $1 \times V$）——这是一处不大但实在的推理优化。

两个值得知道的细节：

- **权重绑定**：$W_{\text{out}}$ 和词嵌入 $E$ 形状相同，可以让二者互为转置（$W_{\text{out}} = E^{\top}$）。这省掉 $V \times d$ 个参数，也是一种正则。GPT-2、Gemma 全系、gpt-oss、Qwen 的小尺寸模型都这么做；Llama 3 8B 及以上、Qwen 7B 及以上则不绑定。
- **采样不是架构**：温度、top-p、思维链、“思考模式”，这些只是决定**怎么用**这个概率分布，网络本身一字未动。同理，SFT 和 RLHF 改变的是权重，不是结构（个别情况下只是往词表里加了几个对话用的特殊 token）。

## 八、参数都花在哪里：口径、显存、精度与量化

把前面各节的参数量汇总起来，可以得到一个稠密 decoder-only 模型的参数公式（GQA + SwiGLU，无偏置）：

$$
P \approx \underbrace{L\big(2d\,h d_{head} + 2\,d\,h_{kv}d_{head} + 3\,d\,d_{ff}\big)}_{\text{L 个 Transformer 块}} + \underbrace{(1 \sim 2)\,V d}_{\text{词嵌入与输出层}}
$$

公式里的每一项都对应前面出现过的矩阵：$W_Q \in \mathbb{R}^{d\times h d_{head}}$，$W_O \in \mathbb{R}^{h d_{head}\times d}$，$W_K, W_V \in \mathbb{R}^{d\times h_{kv}d_{head}}$，$W_1, W_3 \in \mathbb{R}^{d\times d_{ff}}$，$W_2 \in \mathbb{R}^{d_{ff}\times d}$，词嵌入 $E\in\mathbb{R}^{V\times d}$，输出层 $W_{\text{out}}\in\mathbb{R}^{d\times V}$（绑定权重时二者共享）。注意 $h d_{head} = d$ 不是必然的：Llama 3 8B 恰好满足（$32\times128=4096$），但像 Qwen3-235B-A22B 的 $h d_{head}=64\times128=8192$，而 $d=4096$。只有满足 $h d_{head}=d$ 时，$2d\,h d_{head}$ 才简化成 $2d^2$。

代入 Llama 3 8B 的配置（它满足 $h d_{head}=d$）：

| 部分 | 计算式 | 参数量 | 占比 |
| --- | --- | ---: | ---: |
| 注意力 | $32 \times (2 \times 4096^2 + 2 \times 4096 \times 8 \times 128)$ | 13.4 亿 | 16.7% |
| FFN | $3 \times 32 \times 4096 \times 14336$ | 56.4 亿 | 70.2% |
| 词嵌入 | $128256 \times 4096$ | 5.25 亿 | 6.5% |
| 输出层（未绑定） | $128256 \times 4096$ | 5.25 亿 | 6.5% |
| 归一化 | $65 \times 4096$ | 约 27 万 | ≈ 0% |
| **合计** | | **约 80.3 亿** | 100% |

这张表能解释不少架构现象：

1. **FFN 占七成，所以 MoE 的刀砍向 FFN**。模型越大 FFN 占比越高——Llama 3 405B 的 FFN 占了块内参数的 82%，嵌入只占 1%。想增加容量又不增加计算，最划算的就是把 FFN 稀疏化。
2. **注意力参数少，却主导长上下文的成本**。参数量不等于计算量：注意力只有 17% 的参数，但它的 $O(n^2)$ 计算和随长度线性增长的 KV cache，才是长上下文下推理开销的大头。所以注意力的改造方向是“省缓存、省计算”（GQA、MLA、稀疏注意力），而不是省参数。
3. **嵌入层只在小模型里重要**。8B 时占 13%，到 405B 只剩 1%，这解释了为什么权重绑定主要出现在小模型里。
4. **宽度和深度的配比**。Llama 3 从 8B 到 405B，宽度从 4096 增到 16,384，层数从 32 增到 126，宽深比始终在 100–130 之间。更深表达力更强但串行步数更多，更宽对硬件更友好，主流模型都在这附近取平衡。

把视野移到最近的前沿模型，可以看到同样的参数账本在不同方向上被推到极致（配置取自各模型公开的 config 与 Raschka 的架构图鉴）：

| 模型（发布年） | 总参数 / 激活 | 层数 | 注意力 | FFN / MoE | 上下文 |
| --- | --- | ---: | --- | --- | ---: |
| Llama 3.1 405B（2024） | 405B / 405B | 126 | GQA（128 Q / 8 KV） | SwiGLU，$d_{ff}=53{,}248$ | 128K |
| Qwen3.5-27B（2026） | 27B / 27B | 64 | 3:1 混合（Gated DeltaNet + 门控注意力） | SwiGLU，$d_{ff}=17{,}408$ | 262K |
| Qwen3.5-397B-A17B（2026） | 397B / 17B | 60 | 3:1 混合（Gated DeltaNet + 门控注意力） | 512 专家，top-10 + 1 共享 | 262K / 1M |
| DeepSeek-V4-Pro（2026） | 1.6T / 49B | 61 | CSA/HCA + mHC | 384 专家，top-6 + 1 共享 | 1M |
| DeepSeek-V4.1-Flash（2026） | 552B + 196B Engram / 8B–16B | 20 + 20（编/解码） | CSA2 / SWA | 稀疏 MoE | 1M |
| Kimi K3.1 Pro（2026） | 2.8T / 104B | 93 | KDA + 门控 DSA（69 + 24） | 896 专家，top-16 + 2 共享 | 1M |
| GLM-5.4（2026） | 744B / 40B | 78（中间 28 层循环 2 次） | MLA + DSA | 256 专家，top-8 + 1 共享 | 1M |
| MiniMax M4（2026） | 2.74T / 66B | 68 | MSA2 | 384 专家，top-4 + 1 共享 | 1M |

2026 年底的 Qwen4-35B-A3B（35B / 3B，40 层，3:1 Gated DeltaNet + Qwen Sparse Attention，256 专家 top-8 + 1 共享，1M）也延续了这种高稀疏与混合注意力的路线。

几条趋势很清楚：总参数已经进入万亿级（Kimi K3.1 Pro 2.8T、MiniMax M4 2.74T、DeepSeek-V4-Pro 1.6T），激活参数则从几 B 到百余 B 不等；层数普遍比稠密时代的 Llama 3.1 405B（126 层）少，容量主要靠专家数量、稀疏注意力和循环层堆；注意力从 GQA/MLA 转向线性注意力、稀疏注意力和混合架构，上下文统一迈向 1M。稠密模型和 MoE 并不是替代关系——Llama 3.1 405B 和 Qwen3.5-27B 仍代表稠密路线，只是 2026 年的新旗舰几乎都是 MoE 或混合架构。

顺带一提，稠密模型每生成一个 token 的计算量约为“2 × 参数量”次浮点运算（8B 模型约 16 GFLOPs），所以稠密模型里“参数量”和“计算量”几乎是同义词——MoE 打破的正是这个绑定。

### 训练参数量与推理参数量

严格说，模型参数量只有一个 $P$；所谓“训练参数量”和“推理参数量”，说的是同一个 $P$ 在不同阶段如何转化为显存和计算。把容易混淆的几种口径列在一起：

| 口径 | 含义 | 稠密模型 | MoE 模型 |
| --- | --- | --- | --- |
| 总参数 $P_{\text{total}}$ | 所有权重之和，决定权重显存与优化器状态规模 | 8B | 671B |
| 激活参数 $P_{\text{act}}$ | 每个 token 实际经过的那部分权重，决定每 token 计算量 | 等于总参数 | 37B |
| 每 token 推理计算量 | 一次前向 | $2P$ | $2P_{\text{act}}$ |
| 每 token 训练计算量 | 一次前向再加一次反向 | $6P$ | $6P_{\text{act}}$ |

每 token 计算量中的 2 和 6 来自矩阵乘的浮点运算计数：前向时每个权重参与一次乘法和一次加法，约有 $2P$ 次浮点运算；反向传播还要分别对输入激活和权重求梯度，各约 $2P$ 次，共约 $4P$ 次，所以训练是 $2P+4P=6P$，正好是推理的 3 倍。MoE 把 $P$ 换成每 token 实际经过的 $P_{\text{act}}$。以上估算未计注意力的 $O(n^2)$ 项。

显存则要按不同部分分别算（$b$ 表示每个数占的字节数，bf16 为 2）：

| 显存项 | 训练 | 推理 |
| --- | --- | --- |
| 权重 | $P_{\text{total}} \times b_w$；bf16 时约为 $2P_{\text{total}}$ 字节 | $P_{\text{total}} \times b_w$；同样约为 $2P_{\text{total}}$ 字节（量化后更小） |
| 梯度 | $P_{\text{total}} \times b_g$；bf16 时约为 $2P_{\text{total}}$ 字节 | 无 |
| 优化器状态（AdamW） | fp32 主权重 $4P_{\text{total}}$ 字节、一阶动量 $4P_{\text{total}}$ 字节、二阶动量 $4P_{\text{total}}$ 字节，共 $12P_{\text{total}}$ 字节 | 无 |
| 激活与临时量 | $M_{\text{act}}$，随 batch、序列长度和层数增长 | $M_{\text{KV}} + M_{\text{temp}}$：KV cache + 临时激活与工作区 |
| 典型合计 | $(2+2+4+4+4)P_{\text{total}} + M_{\text{act}} = 16P_{\text{total}} + M_{\text{act}}$ 字节 | $P_{\text{total}} \times b_w + M_{\text{KV}} + M_{\text{temp}}$ |

优化器主权重与模型的权重是同一组参数的两份副本：权重（bf16）用于前向/反向，主权重（fp32）供优化器累积小更新，更新后再转回 bf16；只存 bf16 权重会因舍入丢失更新。这两份副本是否都常驻显存取决于实现：显式保存 bf16 权重既免去逐层 cast，也是上面 $16P$ 估算的依据，是大规模训练的常见做法；纯 AMP 风格只保留 fp32 主权重、前向时按层转 bf16，但 PyTorch 的梯度 dtype 跟随参数，梯度也变成 fp32，$4+4+4+4$ 同样是 16 字节/参数，并不省显存；而且转出来的 bf16 权重要留给反向传播使用、到反向经过该层才释放，峰值反而更高。

对 MoE 模型，表中的 $P_{\text{total}}$ 要换成全部专家权重之和：训练时所有专家的权重、梯度和优化器状态都要存，只是通过专家并行分摊到不同卡；推理时同样要常驻全部专家，只是每 token 的计算量按 $P_{\text{act}}$ 算。

三点展开：

1. **训练时账单远不止权重。** 除了权重，还要为每个参数准备梯度、优化器状态和 fp32 主权重，另有随 batch × 序列长度增长的激活值；推理没有梯度和优化器，只有权重加 KV cache。具体怎么算见下一小节。
2. **MoE 的显存按总参数，算力按激活参数。** 训练时所有专家都要更新，优化器状态和权重显存按 $P_{\text{total}}$ 算，但每 token 的前向/反向只走被选中的专家，计算量按 $P_{\text{act}}$ 算。推理时同理：DeepSeek-V3 每 token 只算 37B，却要常驻全部 671B 权重——MoE 省计算，不省显存，训练和推理两端都成立。
3. **训练有、推理未必有的模块。** 例如 DeepSeek-V3 的 MTP 模块推理时可以丢掉，也可以留作推测解码的草稿模型；权重绑定则让总参数少一份 $Vd$。报参数量时应说明这些口径。

所以估算资源时可以用两条粗规则：**显存看总参数 × 每参数字节数（训练再加梯度、优化器和激活）；计算看每 token 经过的参数——稠密是 $P$，MoE 是 $P_{\text{act}}$，训练约为推理的 3 倍（6P vs 2P）。**

### 训练与推理的显存账本

把上一条粗规则展开，训练和推理的显存可以分别写成：

$$
M_{\text{infer}} \approx \underbrace{P_{\text{total}} \cdot b_w}_{\text{权重}} + \underbrace{M_{\text{KV}}}_{\text{缓存}} + \underbrace{M_{\text{temp}}}_{\text{临时激活/工作区}}
$$

$$
M_{\text{train}} \approx \underbrace{P_{\text{total}}\cdot(b_w + b_g + b_{\text{master}} + b_m + b_v)}_{\text{权重、梯度与优化器状态}} + \underbrace{M_{\text{act}}}_{\text{保存的激活}} + \underbrace{M_{\text{buffer}}}_{\text{通信与工作区}}
$$

**推理。** $b_w$ 是每参数字节数（bf16 为 2、FP8 为 1、INT4 约 0.5）。对 MHA/GQA，

$$
M_{\text{KV}} = 2 \times L \times h_{kv} \times d_{head} \times n_{\text{ctx}} \times B \times b_{kv}
$$

其中 $B$ 是并发请求数，$n_{\text{ctx}}$ 是上下文长度，$b_{kv}$ 是 KV 每元素字节数；MLA 把每层每 token 的缓存换成低秩潜在向量（DeepSeek-V3 为 $512 + 64 = 576$ 个数）。$M_{\text{temp}}$ 在 decode 时很小（每个请求只算一个新 token），在 prefill 时一次要处理整段 prompt，峰值明显更高，常用 chunked prefill 压住。

**训练。** bf16 混合精度 + AdamW（fp32 主权重和动量）时，$b_w + b_g + b_{\text{master}} + b_m + b_v = 2 + 2 + 4 + 4 + 4 = 16$ 字节/参数，这就是 8B 模型约 128 GB 静态状态的来源；推理没有梯度和优化器，8B 的 bf16 权重只有 16 GB。

**激活。** 这是训练显存里最不固定的一项。带 FlashAttention、SwiGLU、不做梯度检查点时，可以按每个 token 每层 10–20 个 $d$ 维向量的当量估：

$$
M_{\text{act}} \approx c \cdot L \cdot B \cdot n \cdot d \cdot b_a, \qquad c \approx 10\text{–}20
$$

不开 FlashAttention 还要加 $O(B L h n^2)$ 的注意力矩阵，长序列下很快失控；开梯度检查点只保存每层输入、反向时重算层内中间结果，通常能把激活显存降数倍，代价是约 20–30% 的额外计算。MoE 训练时只有被选中的专家产生 FFN 激活，但所有专家的权重、梯度、优化器状态都要常驻，由专家并行分摊。

代入两个模型（按 $1\text{ GB}=10^9$ 字节，bf16）：

- **Llama 3 8B**：推理权重约 16 GB；KV cache 128 KiB/token，8K 上下文约 1 GiB/条、128K 约 16 GiB/条，再乘并发数 $B$，所以 8K 单请求约 17–19 GB、128K 约 32–35 GB。训练静态状态约 128 GB，单张 80GB 卡放不下，需要 ZeRO/FSDP 切分；每卡还要加 2048-token、batch=1 下约 5–11 GB 的激活（开梯度检查点后更低）。
- **DeepSeek-V3（671B / 激活 37B）**：推理权重 bf16 约 1.34 TB、FP8 约 671 GB；KV cache 68.6 KiB/token，128K 上下文约 8.6 GiB/条。37B 决定每 token 的计算量，显存仍要装下全部 671B 权重，所以即使 FP8 也必须多卡专家并行。训练静态状态按 16 B/参数约 10.7 TB（实际会因 FP8 和优化器精度不同而变化），再加激活和通信，要靠专家并行、流水线并行和 ZeRO 摊到大量 GPU 上。

实际测量通常还要再加 10–20% 的开销：CUDA context、cuBLAS/cuDNN 与 NCCL workspace、PyTorch 分配器的 reserved 与碎片、是否物化大 logits（$B \times n \times V$）、KV cache 的预分配和块开销都要算进去。实践顺序是先用公式算静态项和 KV 上限，留出余量，再用 `torch.cuda.max_memory_allocated()` / `memory_summary()`、Nsight 或推理框架启动时打印的 KV cache 容量做实测校准。

一句话：**训练显存 = 总参数 × 约 16–20 B + 随 batch/序列增长的激活；推理显存 = 总参数 × 权重字节数 + KV cache + 少量临时激活。**

### 参数的精度与量化

参数量回答“有多少个数”，精度回答“每个数占几个字节”。同一个 8B 模型，bf16 是 16 GB，fp8 是 8 GB，int4 约 4 GB——结构和参数量都没变，变的只是存储格式。

| 格式 | 位宽 / 字节 | 特点与常见用途 |
| --- | ---: | --- |
| FP32 | 32 位 / 4 字节 | 32 位浮点；优化器主权重、数值累加 |
| TF32 | 32 位存储，19 位有效 | 张量核上的 fp32 矩阵乘近似，训练常用 |
| BF16 | 16 位 / 2 字节 | 8 位指数 + 7 位尾数，动态范围与 fp32 相同 |
| FP16 | 16 位 / 2 字节 | 5 位指数 + 10 位尾数，范围窄，需要 loss scaling |
| FP8 | 8 位 / 1 字节 | E4M3 / E5M2，需缩放因子；H100/B200 等支持 |
| INT8 | 8 位 / 1 字节 | 整数配缩放/零点；推理量化主流 |
| INT4 / NF4 / MXFP4 | 4 位 / 0.5 字节 | 4 位打包，分组缩放；显存受限推理 |

把上一节显存账本里的各项对应到精度上：

| 显存/参数项（对应上一节） | 训练 | 推理（默认） | 量化后可选 |
| --- | --- | --- | --- |
| 权重 $P_{\text{total}}\times b_w$ | bf16（或 fp16 + loss scaling）；超大规模可用 FP8（E4M3） | bf16（或 fp16） | FP8/INT8（W8A8）；INT4/NF4/MXFP4 仅权重量化（W4A16，激活仍 bf16） |
| 梯度 $P_{\text{total}}\times b_g$ | bf16 存储（累加在 fp32） | 无 | 无 |
| 优化器状态（主权重、动量） | fp32 主权重与一/二阶动量（部分实现用 bf16 状态） | 无 | 无 |
| 激活 $M_{\text{act}}$ / $M_{\text{temp}}$ | bf16（或 fp16）；FP8 训练时线性层激活可降到 FP8 | bf16（或 fp16） | W8A8 时 FP8/INT8；4 位激活需专门方法 |
| KV cache $M_{\text{KV}}$ | 不单独持久保存（K/V 属于激活） | bf16（或 fp16） | FP8/INT8，更激进可用 4 位 |
| 累加与敏感层 | fp32 累加；embedding、归一化、路由器、输出层留 fp32/bf16 | fp32 累加；embedding、输出层、归一化留高精度 | 量化时这些敏感部分通常保留高精度 |

训练默认用 bf16 混合精度：权重和激活用 bf16，主权重、累加和优化器状态保留 fp32；fp16 精度更高但动态范围窄，需要 loss scaling。超大规模训练可以用 FP8（E4M3 + per-block 缩放，如 DeepSeek-V3），但 embedding、归一化、路由等敏感部分仍留在高精度；INT8/INT4 基本不用于从头训练。

推理默认用 bf16。显存或带宽受限时：权重和激活一起降到 FP8/INT8（W8A8）需要硬件低比特算子，8 位通常接近无损；只量化权重的 W4A16/W8A16 主要省显存和访存，4 位权重对数学、代码和长上下文更敏感；KV cache 可单独用 FP8/INT8。解码受显存带宽限制，量化收益最明显；预填充和大 batch 受算力限制，只有硬件支持低比特张量核时才更快。gpt-oss-120b 把 MoE 权重以 MXFP4（4 位微缩放浮点）发布，117B 总参数因此能装进单张 80GB GPU。

常见的量化路线可以按“量化什么”分成四类（PTQ 为训练后量化，QAT 为量化感知训练）：

| 路线 | 量化对象 | 代表方法 | 说明 |
| --- | --- | --- | --- |
| 仅权重量化（PTQ） | 权重 | GPTQ、AWQ、GGUF k-quants、NF4 | W4A16/W8A16；激活保持 bf16，主要省显存和访存 |
| 权重和激活（PTQ） | 权重、激活 | SmoothQuant、FP8 | W8A8；吃低比特矩阵乘算力，需硬件支持 |
| KV cache 量化 | K、V 缓存 | FP8 KV cache、KIVI | 缓存减半或更多，长上下文收益最直接 |
| 量化感知训练（QAT） | 训练中模拟量化 | LLM-QAT、BitNet b1.58 | 4 位以下/三值权重通常需要重训 |

粒度从 per-tensor、per-channel 到 per-group（常见 group size 32–128）越细越准，但缩放参数本身也占约 0.1–0.5 bit/参数。实践中 embedding、输出层、归一化、路由器和首尾层通常保留高精度，主要压缩 FFN/专家权重。

算一笔账：671B 模型 bf16 约 1.34 TB、fp8 约 671 GB、4-bit 约 336 GB；Llama 3 8B 的 128K KV cache 从 bf16 的 16 GiB 降到 fp8 的 8 GiB。精度只是显存上的乘数，不改变模型规模。

所以再回答“这个模型多大”时，至少要追问三件事：**总参数还是激活参数？权重和 KV cache 是什么精度？训练还是推理？** 把这些口径分开，7B、70B、671B 这些数字才有可比性。

## 九、架构演进

| 组件 | 2017：原始 Transformer | 2024–2025：主流做法 | 2025–2026：新趋势 | 演进的驱动力 |
| --- | --- | --- | --- | --- |
| 整体结构 | 编码器—解码器 | Decoder-only | 基本不变 | 训练目标统一、生成高效 |
| 分词 | BPE / WordPiece，约 32K | 字节级 BPE，128K–262K | — | 压缩率、多语言 |
| 位置编码 | 正弦绝对位置 | RoPE | 局部层 RoPE + 全局层 NoPE | 长度外推 |
| 注意力 | MHA，全局 | GQA；MLA；滑动窗口交错 | 线性注意力 / SSM 混合；DSA、CSA 稀疏注意力 | KV cache 与 $O(n^2)$ |
| FFN | ReLU，$4d$ | SwiGLU / GeGLU；细粒度 MoE | 更高稀疏度、哈希路由 | 计算量与参数量解耦 |
| 残差 | 单一残差流 | 单一残差流 | mHC 多残差流 | 训练稳定、表达力 |
| 归一化 | LayerNorm，Post-Norm | RMSNorm，Pre-Norm | 补上 Post-Norm（Sandwich）、QK-Norm | 训练稳定 |
| 输出层 | 线性 + softmax | 同左，可选权重绑定 | 加多 token 预测（MTP）模块 | 训练信号、推测解码 |

下面把几个尚未展开的趋势补上。

### 混合架构：线性注意力与 SSM 回归

注意力的根本问题是它要**完整保存历史**。线性注意力与状态空间模型（SSM）走了另一条路：把历史压缩进一个**固定大小的状态**，每来一个 token 就更新一次。这样计算是 $O(n)$、每 token 的状态是 $O(1)$，KV cache 不再随长度增长。

Mamba 的“选择性”机制让状态的更新依赖输入内容，首次在规模上追平了同尺寸的 Transformer；但它有一个硬伤——状态是**有损压缩**，对“精确回忆前文某个细节”这类任务力不从心。Delta 规则系列改进了更新方式：不再一味累加，而是先减去旧关联再写入新关联，相当于“覆盖”而非“堆积”。Gated DeltaNet 在此基础上加了一个可学习的遗忘门和可并行的分块算法，Kimi Delta Attention 进一步把门控细化到通道级。

实践中的答案是**混合**：大部分层用线性注意力，保留少数几层全局 softmax 注意力负责精确检索。

- Qwen3-Next（2025）与 Qwen3.5（2026）：3:1，每 3 层 Gated DeltaNet 配 1 层门控注意力；
- Kimi Linear（2025）：3:1，每 3 层 Kimi Delta Attention 配 1 层 MLA；
- NVIDIA Nemotron 3：以 Mamba-2 为主，只留少量 GQA 层。

一个经验比例浮出水面：**大约 1/4 的层保留全局注意力就够了**。但它并没有一边倒：线性层在预填充阶段难以像注意力那样并行，固定状态也不便于做前缀缓存。MiniMax M2 系列就刻意坚持全注意力 GQA + QK-Norm，没有滑窗也没有线性层。架构之争远未结束。

### 多 Token 预测（MTP）

标准目标只在每个位置预测下一个 token。MTP 在主干预测 $t+1$ 之外，再挂一个小模块继续预测 $t+2$ 乃至更远，训练时多出一份监督信号。DeepSeek-V3 用了一个 MTP 模块，推理时这个模块正好可以当“草稿模型”做推测解码，一次前向验证多个 token。据 Raschka 的架构图鉴，GLM-4.5、MiniMax M2.5、Step 3.5 等也采用了 MTP。

### 多模态：在同一副骨架上长出来的

视觉语言模型并没有推翻上面的结构：图像先经过一个独立的视觉编码器（通常是 ViT），再由一个投影层（几层 MLP 或交叉注意力）映射成和文本 token 同维度的向量，直接拼进词嵌入序列里送入 LLM。LLM 本身一字不改——这正是 decoder-only + token 化架构的扩展性所在。

## 十、总结

回到最初的问题。一个大语言模型的神经网络，由这样几部分组成：

1. 分词器把文本切成 token，**词嵌入**再把离散的 token 变成向量；
2. **位置编码**（RoPE）注入顺序信息；
3. $L$ 个 **Transformer 块**，每块里：**自注意力**在 token 之间搬运信息，**前馈网络**逐 token 加工并存储知识，两者都通过**残差连接**接入同一条残差流，并靠**归一化**维持稳定；
4. **输出层**把最后的向量投影回词表，得到下一个 token 的概率。

骨架未变，变的是每个零件，而所有变化几乎都能归到三条主线上：

- **可训练性**：Post-Norm → Pre-Norm → RMSNorm → QK-Norm → Sandwich Norm → mHC，一路在给更深、更大的网络兜底；
- **推理效率**：MHA → GQA → MLA → 滑动窗口 / 稀疏注意力 → 线性注意力混合，一路在给 KV cache 和 $O(n^2)$ 减负；
- **容量与计算解耦**：稠密 FFN → MoE，让“模型知道多少”和“每个 token 算多少”分开扩展。

除了结构，参数量本身也有几本账：总参数与激活参数、训练与推理的显存构成、bf16 与 FP8/INT4。评估一个模型要花多少显存和算力，先确认是哪种口径。

最后留一张速查表。下次打开任何模型的 `config.json`，可以对着它把架构在脑子里搭出来（取值仍是 Llama 3 8B）：

```yaml
vocab_size: 128256          # V      词嵌入与输出层的行数
hidden_size: 4096           # d      残差流宽度，从头到尾不变
num_hidden_layers: 32       # L      Transformer 块的数量
intermediate_size: 14336    # d_ff   FFN 的中间维度
num_attention_heads: 32     # h      查询头数
num_key_value_heads: 8      # h_kv   KV 头数：等于 h 是 MHA，等于 1 是 MQA，介于其间是 GQA
rope_theta: 500000.0        # RoPE 的 base，与上下文长度相关
tie_word_embeddings: false  # 输出层是否与词嵌入共享权重
```

## 参考资料

2025 年底至 2026 年的各模型架构细节，主要参考 Sebastian Raschka 维护的 [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery)，并尽量与官方技术报告交叉核对；各组件的经典论文按主题列在下面。

**整体与综述**

- Vaswani et al., 2017. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Brown et al., 2020. [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- Dubey et al., 2024. [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
- Gemma Team, 2025. [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)
- Yang et al., 2025. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- Kaplan et al., 2020. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)；Hoffmann et al., 2022. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

**分词与词嵌入**

- Sennrich et al., 2016. [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)（BPE）
- Press & Wolf, 2016. [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)（权重绑定）

**位置编码**

- Su et al., 2021. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Press et al., 2022. [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)（ALiBi）
- Kazemnejad et al., 2023. [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466)（NoPE）
- Chen et al., 2023. [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)；Peng et al., 2023. [YaRN](https://arxiv.org/abs/2309.00071)

**注意力**

- Shazeer, 2019. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)（MQA）
- Ainslie et al., 2023. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- DeepSeek-AI, 2024. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)（MLA）
- Olsson et al., 2022. [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)；Michel et al., 2019. [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650)
- Jiang et al., 2023. [Mistral 7B](https://arxiv.org/abs/2310.06825)（滑动窗口）；Beltagy et al., 2020. [Longformer](https://arxiv.org/abs/2004.05150)
- Xiao et al., 2023. [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- Dao et al., 2022. [FlashAttention](https://arxiv.org/abs/2205.14135)；Kwon et al., 2023. [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- DeepSeek-AI, 2025. [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)（DSA）
- DeepSeek-AI, 2026. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)（CSA / HCA / mHC）

**线性注意力与 SSM**

- Katharopoulos et al., 2020. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
- Gu & Dao, 2023. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)；Dao & Gu, 2024. [Transformers are SSMs](https://arxiv.org/abs/2405.21060)（Mamba-2）
- Schlag et al., 2021. [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174)（Delta 规则）
- Yang et al., 2024. [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
- Kimi Team, 2025. [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)
- AI21, 2024. [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)

**前馈网络与 MoE**

- Shazeer, 2020. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)（SwiGLU）
- Geva et al., 2021. [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)
- Meng et al., 2022. [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262)（ROME）
- Shazeer et al., 2017. [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)；Fedus et al., 2021. [Switch Transformers](https://arxiv.org/abs/2101.03961)
- Jiang et al., 2024. [Mixtral of Experts](https://arxiv.org/abs/2401.04088)
- Dai et al., 2024. [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)
- Wang et al., 2024. [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)
- DeepSeek-AI, 2024. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

**残差与归一化**

- He et al., 2015. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Elhage et al., 2021. [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- Zhu et al., 2024. [Hyper-Connections](https://arxiv.org/abs/2409.19606)；DeepSeek-AI, 2025. [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)
- Ba et al., 2016. [Layer Normalization](https://arxiv.org/abs/1607.06450)；Zhang & Sennrich, 2019. [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- Xiong et al., 2020. [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- Henry et al., 2020. [Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245)；Zhai et al., 2023. [Stabilizing Transformer Training by Preventing Attention Entropy Collapse](https://arxiv.org/abs/2303.06296)

**精度与量化**

- Dettmers et al., 2022. [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)；Dettmers et al., 2023. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)（NF4）
- Frantar et al., 2023. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- Lin et al., 2023. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- Xiao et al., 2022. [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)
- Liu et al., 2023. [LLM-QAT: Data-Free Quantization Aware Training for Large Language Models](https://arxiv.org/abs/2305.17888)；Ma et al., 2024. [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764)（BitNet b1.58）
- Liu et al., 2024. [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)

**训练目标**

- Gloeckle et al., 2024. [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)
