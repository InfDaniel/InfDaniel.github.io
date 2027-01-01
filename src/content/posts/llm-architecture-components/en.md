---
title: "The Main Components of an LLM's Neural Network Architecture: Following a Token Through the Model"
published: 2026-12-26
description: "Follow a token through its complete journey inside a large language model as we break down the core components of the LLM architecture — token embeddings, positional encoding, self-attention, feed-forward networks, residual connections and normalization, and the output layer — analyzing each one's role, parameter cost, and GPU memory ledger, as well as precision and quantization, and surveying the evolutionary directions of the past two years, such as MoE, MLA, and hybrid attention."
image: ""
tags: [Large Language Models, Transformer, Deep Learning]
category: Learning Notes
draft: false
lang: en
---


**Table of Contents**

- [1. The Big Picture: A Token's Journey](#1-the-big-picture-a-tokens-journey)
  - [Why Decoder-Only](#why-decoder-only)
- [2. Input Side: Tokenization and Token Embeddings](#2-input-side-tokenization-and-token-embeddings)
  - [Tokenizer: The Neural Network's Interface](#tokenizer-the-neural-networks-interface)
  - [Token Embedding: From Discrete to Continuous](#token-embedding-from-discrete-to-continuous)
- [3. Positional Encoding: Telling the Model What Comes Before What](#3-positional-encoding-telling-the-model-what-comes-before-what)
- [4. Self-Attention: The Only Information Channel Between Tokens](#4-self-attention-the-only-information-channel-between-tokens)
  - [Scaled Dot-Product Attention and the Causal Mask](#scaled-dot-product-attention-and-the-causal-mask)
  - [Multi-Head: Running Several Retrievals at Once](#multi-head-running-several-retrievals-at-once)
  - [KV Cache: The Key to Understanding Every Attention Variant](#kv-cache-the-key-to-understanding-every-attention-variant)
  - [Reducing KV: MQA, GQA, MLA](#reducing-kv-mqa-gqa-mla)
  - [Computing Less: Local Attention, Attention Sinks, and Sparse Attention](#computing-less-local-attention-attention-sinks-and-sparse-attention)
- [5. Feed-Forward Network: The Model's Knowledge Base](#5-feed-forward-network-the-models-knowledge-base)
  - [From ReLU to SwiGLU](#from-relu-to-swiglu)
  - [What the FFN Does: Key-Value Memory](#what-the-ffn-does-key-value-memory)
  - [MoE: Making the FFN Sparse](#moe-making-the-ffn-sparse)
- [6. Residual Connections and Normalization: Making Hundred-Layer Networks Trainable](#6-residual-connections-and-normalization-making-hundred-layer-networks-trainable)
  - [Residual Connections](#residual-connections)
  - [Pre-Norm or Post-Norm](#pre-norm-or-post-norm)
  - [RMSNorm and QK-Norm](#rmsnorm-and-qk-norm)
- [7. Output Layer: Back to the Vocabulary](#7-output-layer-back-to-the-vocabulary)
- [8. Where the Parameters Go: Conventions, GPU Memory, Precision, and Quantization](#8-where-the-parameters-go-conventions-gpu-memory-precision-and-quantization)
  - [Training and Inference Parameter Counts](#training-and-inference-parameter-counts)
  - [The GPU Memory Ledger for Training and Inference](#the-gpu-memory-ledger-for-training-and-inference)
  - [Parameter Precision and Quantization](#parameter-precision-and-quantization)
- [9. Architecture Evolution](#9-architecture-evolution)
  - [Hybrid Architectures: Linear Attention and the Return of SSMs](#hybrid-architectures-linear-attention-and-the-return-of-ssms)
  - [Multi-Token Prediction (MTP)](#multi-token-prediction-mtp)
  - [Multimodality: Grown on the Same Skeleton](#multimodality-grown-on-the-same-skeleton)
- [10. Summary](#10-summary)
- [References](#references)

## 1. The Big Picture: A Token's Journey

Start with the overview. The one-sentence version of an LLM looks like this:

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

Written in mathematics, it is a single line:

$$
(t_1, \dots, t_n) \xrightarrow{\;E\;} X \xrightarrow{\;\text{Block}_1\;} \cdots \xrightarrow{\;\text{Block}_L\;} H \xrightarrow{\;\text{Norm},\; W_{\text{out}}\;} \text{logits} \in \mathbb{R}^{n \times V}
$$

A few symbols recur throughout the pipeline, so let's define them up front:

| Symbol | Meaning | Value in Llama 3 8B |
| :--- | --- | ---: |
| $n$ | Sequence length (context length) | 8,192 |
| $V$ | Vocabulary size | 128,256 |
| $d$ | Hidden dimension, i.e., the width of the residual stream | 4,096 |
| $L$ | Number of Transformer blocks | 32 |
| $h$ | Number of query heads | 32 |
| $h_{kv}$ | Number of key-value (KV) heads | 8 |
| $d_{head}$ | Dimension of a single attention head | 128 |
| $d_{ff}$ | Intermediate dimension of the FFN | 14,336 |

Throughout this post, vectors are written as row vectors: a sequence of length $n$ is written as a matrix $X \in \mathbb{R}^{n \times d}$ with one token per row, and weight matrices are written as right-multiplications, e.g., $XW_Q$. This way, the shape change of every operation is visible at a glance.

The most important of these is $d$: from the token embedding to the last layer, every token is represented by a $d$-dimensional vector throughout, and all layers read from and write to the same vector space. This "constant width" design is the prerequisite for understanding residual connections later.

Sorting the pieces of the pipeline into groups, a modern LLM can be broken down into seven components:

| # | Component | Role in one sentence | Trainable parameters |
| :---: | --- | --- | --- |
| 1 | Tokenizer | Converts between text and token ids | None |
| 2 | Token embedding | Turns a token id into a vector | $V \times d$ |
| 3 | Positional encoding | Injects order information | Usually none |
| 4 | Self-attention | Lets tokens at different positions exchange information | About $2d\,h d_{head} + 2\,d\,h_{kv}d_{head}$ per layer |
| 5 | Feed-forward network | Per-token nonlinear transform; the main storage for knowledge | $3\,d\,d_{ff}$ per layer |
| 6 | Residual connection + normalization | Makes a hundred-layer network trainable | $d$ per normalization layer |
| 7 | Output layer | Projects vectors back onto the vocabulary | $V \times d$ |

Components 4, 5, and 6 together form a **Transformer block**, and the whole model is $L$ such blocks stacked end to end. In pseudocode, a block is only three lines:

```python
def block(x):
    x = x + attention(norm(x))   # tokens exchange information
    x = x + ffn(norm(x))         # per-token processing
    return x
```

The sections below go through them one by one, in the order a token passes through them.

### Why Decoder-Only

The original Transformer was an encoder–decoder architecture designed for translation: the encoder understands the source sentence bidirectionally, and the decoder reads the encoder's output through cross-attention. GPT-1 showed that keeping only the decoder and pretraining on "predict the next word" also learns general-purpose representations. Since then, decoder-only has become the overwhelmingly dominant choice, for roughly three reasons:

1. **A unified training objective**: any task can be written as "given the preceding text, continue what follows," with no need to design different output heads for different tasks.
2. **Dense training signal**: the causal mask makes every position in the sequence predict its own next token, so a single forward pass yields $n$ supervision signals.
3. **Efficient generation**: the causal structure guarantees that the intermediate results of past tokens can be cached (the KV cache discussed below), so generating each token only requires computing that token itself.

The encoder–decoder never disappeared; it just retreated for a long time to tasks whose input and output naturally come in two segments, such as translation and speech recognition. Interestingly, according to [Raschka's architecture gallery](https://sebastianraschka.com/llm-architecture-gallery), DeepSeek's V4.1-Flash from 2026 has brought the structure back in the form of a "causal encoder–decoder": the decoder's global KV is taken directly from the encoder's final state.

## 2. Input Side: Tokenization and Token Embeddings

### Tokenizer: The Neural Network's Interface

A neural network can only process numbers, so the first step is to cut the text into tokens and map them to integer ids. Modern LLMs almost universally use **byte-level BPE (Byte-Pair Encoding)**: starting from single bytes, repeatedly merge the most frequent pair of adjacent symbols in the corpus until the vocabulary reaches a preset size. Its advantage is that there are no "out-of-vocabulary words" — no matter how obscure a character, how misspelled a word, or whether it's an emoji, it can always fall back to a byte sequence.

Vocabulary size is the architectural parameter most worth paying attention to here, and it has been inflating over the years:

| Model | GPT-2 | Llama 2 | Llama 3 / DeepSeek-V3 | Qwen series | Gemma 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vocabulary size | ~50K | 32K | 128K | ~152K | 262K |

This is a classic trade-off:

- **Large vocabulary**: the same text is cut into fewer tokens, each token carries more information, and fewer steps are needed to generate the same content — especially friendly to non-Latin languages such as Chinese.
- **Small vocabulary**: the token embedding and output layer are smaller, and the final softmax is cheaper.

It must be emphasized that the tokenizer itself has **no trainable parameters** and, strictly speaking, is not part of the neural network. But it determines the vocabulary size $V$, which in turn determines the shapes of the token embedding and the output layer, so it is usually discussed alongside the architecture.

### Token Embedding: From Discrete to Continuous

The token embedding is a lookup table $E \in \mathbb{R}^{V \times d}$, where row $i$ is the vector of the token with id $i$. A token with id $t$ simply takes row $t$:

$$
x = E[t]
$$

The retrieved $x$ is a $d$-dimensional row vector; stacking the vectors of $n$ tokens row by row gives the $X \in \mathbb{R}^{n \times d}$ that is fed into the Transformer.

This is the only place in the entire model where "the discrete meets the continuous." Llama 3 8B's token embedding has $128{,}256 \times 4{,}096 \approx 525$ million parameters, about 6.5% of the whole model — not small for an 8B model, and even more considerable for smaller models, which is why small models often share it with the output layer (see Section 7).

The token embedding itself only gives each token a static initial vector; its directions have no deliberately designed meaning, and the semantic structure (relations such as "king − man + woman ≈ queen") emerges entirely from co-occurrence statistics during training. Turning the static vector into one that "understands the context" is the work of the $L$ layers that follow.

## 3. Positional Encoding: Telling the Model What Comes Before What

Attention has an easily overlooked property: it is **equivariant** with respect to input order. Shuffle the input tokens and the output is simply shuffled the same way; attention by itself cannot tell "I hit you" from "you hit me." So positional information must be injected separately.

By "where the positional information is added," the approaches fall into three generations:

1. **Absolute positional encoding** (2017–2019): give each position a preset or learned vector $p_i$ and add it directly to the token embedding. The original Transformer used fixed sinusoidal functions; GPT-2 and BERT use learnable position vectors. The drawback is that positions are "absolute," so lengths unseen during training cannot be extrapolated to.
2. **Relative position bias**: T5 and ALiBi do not modify the input but instead add a bias to the attention scores that depends only on the distance between the two positions.
3. **Rotary Position Embedding, RoPE** (proposed in 2021, today's de facto standard): instead of addition, it **rotates** the query and key vectors **by position**, so that their inner product naturally depends only on relative position.

RoPE pairs up the $d_{head}$-dimensional vector of each head two dimensions at a time; the $i$-th pair is rotated by the angle $m\theta_i$ at position $m$:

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

Here $q, k \in \mathbb{R}^{d_{head}}$ are a query and a key vector within a single head, and $i = 0, \dots, d_{head}/2 - 1$ is the pair index. Taking one $2 \times 2$ rotation block for each $i$ and stitching them along the diagonal gives the block-diagonal matrix $R_m \in \mathbb{R}^{d_{head} \times d_{head}}$, so the whole formula is equivalent to $q' = R_m q$. The key vector is rotated in the same way according to its own position $m'$, i.e., $k' = R_{m'} k$. The properties of rotation matrices guarantee that $\langle R_m q,\ R_{m'} k \rangle$ depends only on the angle difference $(m - m')\theta_i$, and this is how relative position information is "woven" into the attention computation.

RoPE won for very practical reasons:

- It adds **no parameters** and acts directly on the Q and K of every layer's attention, decoupled from the token embedding;
- It is a **relative** scheme, so length extrapolation works better;
- Tuning the hyperparameter `rope_theta` (i.e., the base) changes the wavelength distribution of the frequency components, thereby supporting longer contexts — Llama 2's base is 10,000, Llama 3 raised it to 500,000, and models targeting 128K and longer contexts commonly set it to several hundred thousand up to over ten million.

When extending the context window after pretraining, the mainstream approach is likewise to adjust only RoPE's frequencies (positional interpolation, NTK-aware scaling, YaRN) followed by a small amount of continued training.

> **Not every layer needs positional encoding**
>
> Because the causal mask itself implies "before / after" information, a decoder-only model can learn order even with no positional encoding at all. SmolLM3 leaves one out of every four layers without RoPE; the global attention layers of Kimi Linear likewise add no positional encoding.

## 4. Self-Attention: The Only Information Channel Between Tokens

This is where the Transformer gets its name, and it is also the component most often modified. Let's first get the most basic version straight, then look at why it gets modified.

### Scaled Dot-Product Attention and the Causal Mask

Each token's vector first passes through three projection matrices and takes on three roles. Let the input to a layer be $X \in \mathbb{R}^{n \times d}$; then

$$
Q = XW_Q \in \mathbb{R}^{n \times h d_{head}},\qquad
K = XW_K \in \mathbb{R}^{n \times h_{kv} d_{head}},\qquad
V = XW_V \in \mathbb{R}^{n \times h_{kv} d_{head}}
$$

where $W_Q \in \mathbb{R}^{d \times h d_{head}}$ and $W_K, W_V \in \mathbb{R}^{d \times h_{kv} d_{head}}$; $h_{kv} = h$ for MHA (multi-head attention, next subsection) and $h_{kv} < h$ for GQA/MQA (covered later). $h d_{head}$ does not necessarily equal $d$: common configurations such as Llama 3 happen to take $h d_{head} = d$, but many models set $d_{head}$ independently, making $h d_{head}$ greater or less than $d$. Splitting the last dimension by head gives $h$ matrices $Q_i \in \mathbb{R}^{n \times d_{head}}$ and $h_{kv}$ groups of $K_j, V_j \in \mathbb{R}^{n \times d_{head}}$: in MHA the two correspond one-to-one, while in GQA several query heads share the same group of K and V (see below).

- **Query**: what information I am looking for;
- **Key**: how I can be retrieved;
- **Value**: once selected, the content I actually provide.

Then the dot product of Q and K scores how related any two tokens are, and after normalizing into weights, it takes a weighted sum of V. Taking MHA as the example, for a single head $i$:

$$
A_i = \text{softmax}\!\left(\frac{Q_iK_i^{\top}}{\sqrt{d_{head}}} + M\right) \in \mathbb{R}^{n \times n},
\qquad
\text{head}_i = A_i V_i \in \mathbb{R}^{n \times d_{head}}
$$

where $M \in \mathbb{R}^{n \times n}$ is the **causal mask**: positions with $j > i$ (the future) are set to $-\infty$, which gives weight 0 after softmax, guaranteeing that the token at position $i$ can only see itself and earlier tokens. One key shape is that of $Q_iK_i^\top$: the $(p, q)$-th element is exactly the inner product of the query at position $p$ and the key at position $q$, so the score matrix is $n \times n$, and each row corresponds to one position's "whom should I look at."

A few design details are worth pausing on:

- **Why divide by $\sqrt{d_{head}}$**: at large dimensions, the variance of the dot product of random vectors is proportional to the dimension; without scaling, the softmax would enter its saturation region and the gradients would be close to 0.
- **Complexity**: dotting every Q with every K costs $O(n^2 d)$ per layer, and the $n \times n$ attention matrix must also be stored. This is the root of all the Transformer's efficiency problems at long context, and nearly all the variants in the following sections target exactly this.
- **The only information channel**: the FFN is computed independently per token, so for information at position $i$ to reach position $j$, it must go through the attention of some layer.

### Multi-Head: Running Several Retrievals at Once

One set of Q, K, V can only produce one kind of weighted average, which is limited in expressiveness. **Multi-head attention (MHA)** splits the $d$-dimensional vector into $h$ pieces of $d_{head} = d/h$ dimensions each, runs attention independently on each, then concatenates the results and passes them through an output projection $W_O$:

$$
\text{head}_i = \text{Attention}(XW_Q^i,\ XW_K^i,\ XW_V^i), \qquad
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W_O
$$

where $W_Q^i, W_K^i, W_V^i \in \mathbb{R}^{d \times d_{head}}$; in MHA, concatenating the projections of all heads gives the earlier $W_Q \in \mathbb{R}^{d \times h d_{head}}$ and $W_K, W_V \in \mathbb{R}^{d \times h d_{head}}$; the output projection maps the concatenated $h d_{head}$-dimensional result back to $d$ dimensions, so $W_O \in \mathbb{R}^{h d_{head} \times d}$. Different heads can attend to different kinds of relations: some watch the previous token, some track bracket matching, and some handle copy patterns such as "if A appeared earlier, predict B" (the so-called induction heads). In MHA, $h_{kv} = h$ and a layer has $4d\,h d_{head}$ parameters; GQA only shrinks the output dimension of $W_K$ and $W_V$ to $h_{kv}d_{head}$, bringing the total to $2d\,h d_{head} + 2d\,h_{kv}d_{head}$. Only when $h d_{head} = d$ additionally holds does this simplify to the commonly cited "four $d\times d$ matrices, $4d^2$ in total" (MHA) or $2d^2 + 2d h_{kv} d_{head}$ (GQA).

Stringing one multi-head attention pass together by tensor shape gives the following table (using a single head as the example):

| Step | Expression | Shape |
| --- | --- | --- |
| Input | $X$ | $n \times d$ |
| Projection | $Q = XW_Q$, $K = XW_K$, $V = XW_V$ | $n \times h d_{head}$, $n \times h_{kv} d_{head}$, $n \times h_{kv} d_{head}$ |
| Split into heads | $Q_i$, $K_i$, $V_i$ | all $n \times d_{head}$ |
| Scoring | $S_i = Q_iK_i^\top / \sqrt{d_{head}}$ | $n \times n$; the $(p,q)$-th entry is the score of position $p$ against position $q$ |
| Mask + softmax | $A_i = \text{softmax}(S_i + M)$ | $n \times n$, each row sums to 1 |
| Weighted sum | $O_i = A_iV_i$ | $n \times d_{head}$ |
| Concatenation + output projection | $\text{Concat}(O_1, \dots, O_h)\,W_O$ | $n \times d$ |

In GQA, the $i$-th query head does not use its own $K_i, V_i$ but the $K_{g(i)}, V_{g(i)}$ of the KV group it belongs to. Taking Llama 3 8B as an example: $h = 32$, $h_{kv} = 8$, $d_{head} = 128$, and every 4 query heads share 1 group of KV, so $W_Q$ is $4096 \times 4096$, $W_K, W_V$ are $4096 \times 1024$, and $W_O$ is $4096 \times 4096$; the input $X$ to a layer is $n \times 4096$, and the score matrix of each head is still $n \times n$.

Interestingly, researchers found early on that **many heads are redundant**, and pruning some of them at inference time has little impact on performance. This foreshadowed the later reduction in KV heads.

### KV Cache: The Key to Understanding Every Attention Variant

**What is stored in the cache.** Every layer maintains its own copy of the cache; looking at any one layer, when each new token is generated, the new token only needs to use its own query to attend to the historical positions, and the only things of the historical positions that get read repeatedly are their keys and values. Therefore, within each KV head, $k_j, v_j \in \mathbb{R}^{d_{head}}$ are cached for every processed position $j$. When generation reaches the $t$-th position, this layer's cache is

$$
K_{\le t},\ V_{\le t} \in \mathbb{R}^{t \times h_{kv} \times d_{head}}
$$

When a new token arrives, a row is appended along the $t$ dimension. In contrast, Q is not cached — the Q of old tokens serves only their own output and is no longer needed once computed; the attention weights are not cached either — they depend on the current token's Q and all become invalid when the Q changes; the FFN is computed per position and has no cross-token state to cache. MLA goes further: what it caches is a 512-dimensional latent vector plus a 64-dimensional RoPE key per layer per token, rather than the full K and V (see later).

**Why caching works: write out the computation for an arbitrary layer and position $j$.** Below we look at only one arbitrary layer and omit the layer index. Let the input to this layer at position $j$ be $x_j$, and let $W_Q, W_K, W_V$ be the model parameters of this layer:

$$
q_j = x_j W_Q,\qquad k_j = x_j W_K,\qquad v_j = x_j W_V
$$

The attention output at position $j$ is

$$
o_j = \sum_{i \le j} \alpha_{ji} v_i,
\qquad
\alpha_{ji} = \frac{\exp\!\left(q_j k_i^\top / \sqrt{d_{head}}\right)}
{\sum_{i' \le j} \exp\!\left(q_j k_{i'}^\top / \sqrt{d_{head}}\right)}
$$

The causal mask restricts the sum to $i \le j$, so $o_j$ depends only on the first $j$ positions. This holds for every layer; if some layer's input $x_i$ depends only on the first $i$ tokens, then $o_i$, as well as the output after the residual and the FFN, also depends only on the first $i$ tokens, and so does the input to the next layer. By induction over the layers, $k_i, v_i$ at any layer are determined only by the first $i$ tokens and, once written, will never be changed by later tokens.

Now look at the formula for $o_j$ again: for the output at position $j$, the quantities that depend on the current position $j$ are its own $q_j$ (and the $k_j, v_j$ in the $i=j$ term); the only quantities that depend on earlier positions are $k_i, v_i$ ($i < j$). $k_i = x_i W_K$ and $v_i = x_i W_V$ are determined only by position $i$'s own input and the model parameters, and have nothing to do with the current position $j$. Therefore, when processing reaches position $j$, the $k_i, v_i$ for all earlier $i < j$ have already been computed and will not change; when position $j+1$ is processed, these $k_i, v_i$ are exactly the same as they were just now. Saving this $j$-independent common part is the KV cache: each step only needs to compute the current position's own $q, k, v$, then append the new $k, v$.

The cache is not free either: it grows linearly with $t$, and every generation step must read the entire cache from GPU memory, while each cached entry participates in very few multiply-adds, so the arithmetic intensity is very low. Thus, during long-context generation, the bottleneck shifts from compute to **memory capacity and bandwidth** — the larger the cache, the fewer requests can be served concurrently, and the slower each step. This is exactly the problem all the attention variants below set out to solve.

**How large the cache is.** For MHA/GQA:

$$
\text{KV cache} = 2 \times L \times h_{kv} \times d_{head} \times n \times b_{kv}
$$

The leading 2 is for K and V each having a copy, $n$ is the current context length, and $b_{kv}$ is the number of bytes per element. Plugging in Llama 3 8B (bf16, $b_{kv}=2$), each token takes $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes, i.e., 128 KiB; an 8K context takes 1 GiB and 128K takes 16 GiB — as large as the bf16 weights of the 8B model (about 16 GB). Note that this is the cache for a **single request**; in practice it must be multiplied by the number of concurrent requests, and compression schemes such as MLA are computed separately according to their own structures. The KV cache is not a model parameter, yet it competes with the weights for the same GPU memory; this is the number one bottleneck of long-context inference.

**In essence, every attention variant below answers the same question: how to store a little less K and V, or compute a little less attention.**

### Reducing KV: MQA, GQA, MLA

| Scheme | Number of KV heads | KV cache relative to MHA | Representative models |
| --- | --- | --- | --- |
| MHA | $h$ | 1× | Original Transformer, BERT, GPT-2, Llama 2 7B/13B |
| MQA | 1 | $1/h$ | PaLM |
| GQA | $g$, in between (commonly 8) | $g/h$ | Llama 2 70B, Llama 3, Qwen, Mistral, Gemma |
| MLA | Not measured in heads | Under 2% | DeepSeek-V2/V3, Kimi K2, Mistral Large 3 |

- **MQA (multi-query attention, 2019)**: all query heads share the same group of K and V, shrinking the cache directly to $1/h$, but with a noticeable loss in quality.
- **GQA (grouped-query attention, 2023)**: a compromise. The $h$ query heads are divided into $g$ groups, each sharing one group of K and V. All Llama 3 sizes use 8 KV heads (even 405B), reducing the cache to $1/4$ of MHA (8B) and even $1/16$ (405B), with almost no loss in quality. It is already the default choice for dense models today.
- **MLA (multi-head latent attention, DeepSeek-V2, 2024)**: a different idea. Instead of sharing between heads, it applies **joint low-rank compression** to the K and V of all heads into a very small latent vector (512 dimensions in DeepSeek-V3); the cache stores only this vector, and when needed, the up-projection matrices restore each head's K and V. The up-projection matrices can be absorbed into $W_Q$ and $W_O$ at inference time, adding no computation. Since RoPE's rotation is position-dependent and cannot be absorbed, MLA additionally gives each head a small shared key vector with RoPE to carry positional information. In the end, each token caches only $512 + 64 = 576$ numbers per layer, whereas MHA with the same 128 heads of 128 dimensions each needs $2 \times 128 \times 128 = 32{,}768$ — under 2% of the original.

Putting real models side by side makes it more intuitive (figures from Raschka's LLM Architecture Gallery, bf16):

| Model | Total parameters | Attention scheme | KV cache per token |
| --- | --- | --- | ---: |
| Llama 3 8B | 8B | 32 layers of GQA (8 KV heads) | 128 KiB |
| DeepSeek-V3 | 671B (37B active) | 61 layers of MLA | 68.6 KiB |
| Qwen3-Next-80B-A3B | 80B (3B active) | 3:1 hybrid (Gated DeltaNet + gated attention) | 24 KiB |
| Kimi Linear-48B-A3B | 48B (3B active) | 3:1 hybrid (KDA + MLA) | 7.9 KiB |
| DeepSeek-V4-Pro | 1.6T (49B active) | 61 layers of CSA/HCA | 9.6 KiB |

With total parameter counts differing by tens or even hundreds of times, the KV cache per token is instead an order of magnitude smaller — the most intuitive demonstration of architectural evolution.

### Computing Less: Local Attention, Attention Sinks, and Sparse Attention

- **Sliding window attention (SWA)**: each token only looks at the most recent $w$ tokens. Mistral 7B ($w = 4096$) uses a sliding window in every layer; Gemma 2 alternates one local layer with one global layer; Gemma 3 further goes to 5 local layers per 1 global layer with the window shrunk to 1024; gpt-oss has a window of only 128, with local and global alternating layer by layer. Stacked window layers expand the receptive field layer by layer (a stack of $L$ layers with window $w$ can theoretically see about $L \times w$ tokens), so only a few global layers are needed to provide long-range direct connections, and only the global layers' KV cache grows unboundedly with context.
- **Attention sink**: StreamingLLM found that since softmax weights must sum to 1, attention always has to be "spent" somewhere, and the few tokens at the start of the sequence absorb a lot of attention regardless of their content, acting as an outlet; once they are pushed out of the window, the model's output collapses. gpt-oss turned this phenomenon into a formal component: each head learns a constant extra logit, equivalent to a virtual token that is always visible but provides no content, making sliding window attention more stable.
- **Trainable sparse attention**: a more thorough approach is to let the model decide where to look. **DSA**, proposed in DeepSeek-V3.2, uses a lightweight "lightning indexer" to score all historical tokens for the current query, and only the top 2048 are selected for full attention, reducing complexity from $O(n^2)$ to $O(nk)$. DeepSeek-V4 goes further: **CSA** first compresses several adjacent KVs into one entry before top-k selection, and **HCA** provides a coarse global overview at a much higher compression ratio, with the two kinds of layers used in combination. According to official figures, at 1M context the per-token decode compute of DeepSeek-V4-Pro is 27% of V3.2's, and the KV cache is 10% of V3.2's.

## 5. Feed-Forward Network: The Model's Knowledge Base

### From ReLU to SwiGLU

In every Transformer block, attention is immediately followed by a per-position feed-forward network (FFN). The original version was two linear layers with a ReLU in between:

$$
\text{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2
$$

For a single token, $x \in \mathbb{R}^{1 \times d}$, $W_1 \in \mathbb{R}^{d \times 4d}$, $W_2 \in \mathbb{R}^{4d \times d}$, and the intermediate result is a row of $4d$ dimensions; for a whole sequence, replacing $x$ with $X \in \mathbb{R}^{n \times d}$ makes the intermediate shape $n \times 4d$, with the same set of matrices acting independently on each row.

Modern models have almost all switched to **gated GLU variants**, the most common being SwiGLU:

$$
\text{FFN}(x) = \big(\underbrace{\text{Swish}(xW_1)}_{\text{gate branch}} \odot \underbrace{xW_3}_{\text{linear branch}}\big)\,W_2,
\qquad \text{Swish}(z) = z \cdot \sigma(z)
$$

where $\odot$ denotes element-wise multiplication (the Hadamard product) and $\sigma(z) = 1/(1 + e^{-z})$ is the sigmoid function (Swish is also often written as SiLU); $W_1, W_3 \in \mathbb{R}^{d \times d_{ff}}$ (colloquially the gate and up projections) and $W_2 \in \mathbb{R}^{d_{ff} \times d}$ (down). For $n$ tokens, both $XW_1$ and $XW_3$ are $n \times d_{ff}$, and their element-wise product is still $n \times d_{ff}$; multiplying by $W_2$ returns to $n \times d$. To keep the parameter count on par with the original $4d$ FFN, $d_{ff}$ is often taken as $\frac{8}{3}d \approx 2.67d$ (actual models adjust this based on experiments, e.g., Llama 3 8B uses 14,336). The Gemma series uses GeGLU, which replaces Swish with GELU.

What gating brings is **multiplicative, input-dependent feature selection**: the linear branch computes "which features are present," and the gate branch decides dimension by dimension "how much passes through." Empirically, it achieves lower perplexity at the same parameter count, at the cost of just one extra matrix.

### What the FFN Does: Key-Value Memory

The FFN is computed independently per token — this is its most essential difference from attention. Attention is responsible for **moving** information between tokens, while the FFN is responsible for **processing and storing** the information that has been moved.

Research in mechanistic interpretability ([Geva et al., 2021](https://arxiv.org/abs/2012.14913)) provides a very convincing picture: **the first layer of the FFN acts as "keys," matching detectable patterns in the input; the second layer acts as "values," determining which tokens' information to inject into the output**. In other words, the FFN is a giant key-value memory table, and factual knowledge is mainly stored here. Work such as [ROME](https://arxiv.org/abs/2202.05262) further verified this causally: directly modifying the weights of a middle-layer FFN can rewrite a fact the model has memorized. This also explains why the FFN is the parameter hog (see Section 8): what the model "knows" is mostly embodied in the FFN.

### MoE: Making the FFN Sparse

The problem with a dense FFN is that every token has to pass through the same FFN, so the compute grows linearly with the parameter count. The idea of **mixture of experts (MoE)** is to prepare $N$ structurally identical FFNs (experts) but have each token go through only a few of them.

$$
g(x) = \text{softmax}(xW_g) \in \mathbb{R}^{1 \times N},
\qquad W_g \in \mathbb{R}^{d \times N}
$$

$$
y = \sum_{i \in \text{TopK}(g(x))} g_i(x)\cdot E_i(x) \in \mathbb{R}^{1 \times d}
$$

where $x \in \mathbb{R}^{1 \times d}$ is the row vector of a single token and $g_i(x) \in \mathbb{R}$ is the weight of the $i$-th expert; each expert $E_i$ is simply a SwiGLU FFN with the same shapes as above: $W_{1,i}, W_{3,i} \in \mathbb{R}^{d \times d_{ff}}$, $W_{2,i} \in \mathbb{R}^{d_{ff} \times d}$, mapping $1 \times d$ to $1 \times d$. Laying out the pipeline and shapes:

| Step | Single token | $n$ tokens |
| --- | --- | --- |
| Input | $x: 1 \times d$ | $X: n \times d$ |
| Router scoring | $xW_g: 1 \times N$ | $XW_g: n \times N$ |
| Router weights | $g(x) = \text{softmax}(xW_g): 1 \times N$ | softmax on each row |
| Take top-k and pass through experts | select $k$ experts, $E_i(x): 1 \times d$ | each token selects its own $k$ experts and gets its own $1 \times d$ |
| Weighted sum | $y: 1 \times d$ | $Y: n \times d$ |

The router and the experts both act on each token independently; the output shape is still $n \times d$, the same as the attention sublayer's output, so it can be added directly back to the residual stream. The attention layers stay dense and shared; MoE only replaces the FFN. This gives the model two sizes: **total parameters** (capacity) and **active parameters** (the compute actually used per token), and the two are decoupled.

Taking the frontier models of 2026 as examples (total / active parameters):

- DeepSeek-V4-Pro: 1.6T / 49B (about 3.1%), top-6 of 384 routed experts, plus 1 shared expert.
- Kimi K3.1 Pro: 2.8T / 104B (about 3.7%), top-16 of 896 experts, plus 2 shared experts, using LatentMoE.
- GLM-5.4: 744B / 40B (about 5.4%), top-8 of 256 experts, plus 1 shared expert; the middle 28 layers are executed twice in a loop.
- MiniMax M4: 2.74T / 66B (about 2.4%), top-4 of 384 experts, plus 1 shared expert.
- Qwen3.5-397B-A17B: 397B / 17B (about 4.3%), top-10 of 512 experts, plus 1 shared expert; the sibling Qwen3.5-35B-A3B is 35B / 3B with top-8 of 256 plus 1 shared.
- DeepSeek-V4.1-Flash: 552B + 196B Engram, about 8B / 16B active for prefill / decode, combining sparse MoE with a causal encoder–decoder structure.

As can be seen, the total parameters of frontier MoE models have entered the trillion scale, activation ratios are mostly pressed down to 2%–6%, the number of experts falls between 256 and 896, and top-k between 4 and 16.

A few design points:

1. **Expert granularity**: how many experts the same FFN capacity is sliced into, and how wide each expert is ($d_e/d$). Fine-grained (many and narrow) allows more combinations and better specialization, but routing and communication are expensive; coarse-grained (wide with fewer activated) makes each expert stronger and is hardware-friendly, but the combinations are limited. For example, Qwen3.5-397B-A17B uses 512 experts of width 1024 (top-10), while MiniMax M4 uses experts of width 5120 (top-4).
2. **Shared experts**: keep 1–2 experts that are always active to carry general knowledge, letting the routed experts focus on specialization.
3. **Load balancing**: avoid experts that are "some overloaded, some idle." Common techniques include auxiliary losses, auxiliary-loss-free adjustable biases, and hash routing in some layers.
4. **Cost**: all experts must stay resident in GPU memory, expert parallelism brings heavy all-to-all communication, and routing drifts easily during fine-tuning; MoE saves compute, not memory.

## 6. Residual Connections and Normalization: Making Hundred-Layer Networks Trainable

### Residual Connections

Each sublayer's output does not "replace" the input but is "added" to it:

$$
x \leftarrow x + F(x)
$$

This trick, which came from ResNet in 2015, has been standard equipment since the Transformer was born. It matters because it leaves gradients an unobstructed **identity path**: when differentiating, $\partial\,(x + F(x)) / \partial x = 1 + F'(x)$, and that $1$ guarantees the gradient will not vanish as it passes through layer after layer; each sublayer only needs to learn what to **correct** on top of its input, rather than rebuilding the entire representation from scratch.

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

The tensor shape along the entire residual stream is always $n \times d$: each sublayer reads it in, writes out a result of the same shape, and adds it element-wise; normalization is likewise performed along the last dimension (the $d$ components of each token) and does not change the shape.

Unrolling the updates of all $L$ layers gives a more useful perspective — the **residual stream**. Let $h_j^{(l)} \in \mathbb{R}^d$ be the vector at position $j$ after layer $l$; then

$$
h_j^{(L)} = \underbrace{E[t_j]}_{\text{token embedding}} + \sum_{l=1}^{L}\Big(a_j^{(l)} + m_j^{(l)}\Big)
$$

where $a_j^{(l)}$ is the vector that layer $l$'s attention writes back at position $j$ (the concatenated head outputs multiplied by $W_O$), and $m_j^{(l)}$ is the vector that layer's FFN writes back at position $j$; both are $d$-dimensional. Every token keeps the same $d$-dimensional "slot" at every layer; sublayers do not replace it, they only add to it:

- **FFN** reads only position $j$'s own slot and writes its result back only to that slot;
- **attention** uses position $j$'s slot to generate its query, while reading the keys and values generated from all positions' slots, and in the end writes its result back only to position $j$'s slot.

So you can picture the residual stream as a **bulletin board** with one board per token: every layer reads the current representation from the board and adds its processed result back onto it; information exchange between positions can only be done through attention "reading someone else's board and writing to its own." Stacking layers does not change the size of the board, it just keeps accumulating what has been written — and this is exactly the basis on which interpretability research decomposes a model into "what each head / FFN writes into the residual stream."

In 2026, this "bulletin board" itself was remodeled. **mHC (Manifold-Constrained Hyper-Connections)** in DeepSeek-V4 expands each token's single residual stream into $m$ parallel streams (DeepSeek-V4 takes $m=4$). Let the $m$ streams of layer $l$ be $X_l \in \mathbb{R}^{m \times d}$; the forward pass of one layer is written

$$
X_{l+1} = H_l^{\text{res}} X_l + (H_l^{\text{post}})^{\top} F_l\!\left(H_l^{\text{pre}} X_l\right)
$$

where $H_l^{\text{pre}}, H_l^{\text{post}} \in \mathbb{R}^{1 \times m}$ handle reading and writing between the $m$ streams and a sublayer's single $d$-dimensional input/output, and $H_l^{\text{res}} \in \mathbb{R}^{m \times m}$ handles mixing between streams; when $m=1$ it degenerates into the standard $x + F(x)$. $F_l$ is still ordinary attention or FFN, with input and output still $d$-dimensional, so the amount of computation is essentially unchanged. To prevent the signal from growing exponentially with depth after multiple streams are mixed, mHC constrains only the cross-layer-multiplied $H_l^{\text{res}}$ to be a doubly stochastic matrix (non-negative, with each row and column summing to 1, approximated by Sinkhorn iterations; DeepSeek-V4 uses 20), which keeps its spectral norm at most 1; $H^{\text{pre}}, H^{\text{post}}$ only need a Sigmoid for a non-negative bounded constraint. The cost is the extra mixing computation and the GPU memory occupied by the multiple streams.

### Pre-Norm or Post-Norm

Whether normalization sits inside or outside the residual branch is the watershed for training stability.

| | Formulation | Representatives | Characteristics |
| --- | --- | --- | --- |
| Post-Norm | $x \leftarrow \text{Norm}(x + F(x))$ | Original Transformer, BERT | Cleaner representations, but the identity path is broken by Norm; too deep to train, requires warmup |
| Pre-Norm | $x \leftarrow x + F(\text{Norm}(x))$ | GPT-2, Llama, Qwen | Clean identity path, stable training, tolerant of hyperparameters |
| Sandwich | A Norm before and after each sublayer | Gemma 2/3, OLMo 2 | Balances stability with representation quality |

Pre-Norm became the mainstream, at the cost that the norm of the residual stream itself keeps growing with depth — the sublayers' outputs are only added, never normalized, so later and later layers contribute relatively less and less, and the network's "effective depth" is discounted. That is why Pre-Norm models must add a Final Norm after the last layer (usually also RMSNorm), pressing the depth-growing residual stream norm back to a reasonable scale so that the input to the output layer and the logits stay stable; that is, before entering the LM head, compute $\text{logits} = \text{Norm}_{\text{final}}(h^{(L)})\,W_{\text{out}}$. It is done only once, after all layers have finished, and does not participate in the inter-layer residual path, so it differs from the Post-Norm done in every block.

Incidentally, some models compute attention and the FFN in parallel, written $x + \text{Attn}(\text{Norm}(x)) + \text{FFN}(\text{Norm}(x))$, saving one serial wait and helping throughput; PaLM and Cohere's Command series use this kind of parallel block.

### RMSNorm and QK-Norm

LayerNorm first subtracts the mean, then divides by the standard deviation, and finally scales and shifts ($\mu$ and $\sigma^2$ are respectively the mean and variance of the current token's $d$-dimensional vector, $\gamma, \beta \in \mathbb{R}^d$ are learnable parameters, and $\odot$ still denotes element-wise multiplication):

$$
\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

**RMSNorm** drops both the mean subtraction and the bias, using only the root mean square for scaling:

$$
\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
$$

One fewer reduction (no need to compute the mean), the mean-subtraction step saved, and one fewer set of bias parameters; it is faster with comparable results. Models since Llama basically all use it.

**QK-Norm** is a dedicated stabilization measure for attention. In a Pre-Norm structure, the norm of the residual stream grows during training, the Q and K vectors grow along with it, the magnitude of the attention logits gets out of hand, and the softmax either collapses onto a single token or is dominated by a few outliers, so spikes tend to appear late in training. Before computing the dot product, QK-Norm applies a (usually parameter-free) RMSNorm to each head's Q and K, pinning down the magnitude of the logits. The frontier models of 2026 — Qwen3.5, Qwen4, DeepSeek-V4, MiniMax M3.1/M4 — all adopt QK-Norm or an equivalent Q/K normalization; earlier, Gemma 3 used it to replace Gemma 2's logits soft-capping.

## 7. Output Layer: Back to the Vocabulary

The last layer's output is still one $d$-dimensional vector per position (an $n \times d$ matrix for the whole sequence), but what we want is a probability over the vocabulary. The output layer does two things:

$$
\text{logits} = \text{Norm}(h^{(L)})\,W_{\text{out}}, \qquad
p = \text{softmax}(\text{logits}), \qquad W_{\text{out}} \in \mathbb{R}^{d \times V}
$$

Here $h^{(L)} \in \mathbb{R}^{n \times d}$, and the product gives $\text{logits} \in \mathbb{R}^{n \times V}$; the softmax normalizes the $V$ scores of each row (each position). $W_{\text{out}}$ is called the **LM head**; in essence it takes the inner product of the hidden vector with each token's "representation," and the higher the score, the more likely that token is to be the next token. During training, all $n$ rows go through cross-entropy; during autoregressive inference, only the last position's next-token distribution is needed, so the LM head computes only the last row ($1 \times d$ times $d \times V$, giving $1 \times V$) — a small but real inference optimization.

Two details worth knowing:

- **Weight tying**: $W_{\text{out}}$ and the token embedding $E$ have the same shape, so the two can be made transposes of each other ($W_{\text{out}} = E^{\top}$). This saves $V \times d$ parameters and also acts as a regularizer. GPT-2, the entire Gemma line, gpt-oss, and Qwen's smaller sizes all do this; Llama 3 8B and above and Qwen 7B and above do not tie.
- **Sampling is not architecture**: temperature, top-p, chain of thought, "thinking mode" — these only determine **how** the probability distribution is used; the network itself is untouched. Likewise, SFT and RLHF change the weights, not the structure (except in isolated cases where a few special tokens for conversation are added to the vocabulary).

## 8. Where the Parameters Go: Conventions, GPU Memory, Precision, and Quantization

Adding up the parameter counts from the previous sections gives the parameter formula for a dense decoder-only model (GQA + SwiGLU, no biases):

$$
P \approx \underbrace{L\big(2d\,h d_{head} + 2\,d\,h_{kv}d_{head} + 3\,d\,d_{ff}\big)}_{\text{L Transformer blocks}} + \underbrace{(1 \sim 2)\,V d}_{\text{token embedding and output layer}}
$$

Every term in the formula corresponds to a matrix seen earlier: $W_Q \in \mathbb{R}^{d\times h d_{head}}$, $W_O \in \mathbb{R}^{h d_{head}\times d}$, $W_K, W_V \in \mathbb{R}^{d\times h_{kv}d_{head}}$, $W_1, W_3 \in \mathbb{R}^{d\times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff}\times d}$, the token embedding $E\in\mathbb{R}^{V\times d}$, and the output layer $W_{\text{out}}\in\mathbb{R}^{d\times V}$ (shared when weights are tied). Note that $h d_{head} = d$ is not a given: Llama 3 8B happens to satisfy it ($32\times128=4096$), but Qwen3-235B-A22B, for instance, has $h d_{head}=64\times128=8192$ while $d=4096$. Only when $h d_{head}=d$ does $2d\,h d_{head}$ simplify to $2d^2$.

Plugging in Llama 3 8B's configuration (which satisfies $h d_{head}=d$):

| Component | Formula | Parameters | Share |
| --- | --- | ---: | ---: |
| Attention | $32 \times (2 \times 4096^2 + 2 \times 4096 \times 8 \times 128)$ | 1.34B | 16.7% |
| FFN | $3 \times 32 \times 4096 \times 14336$ | 5.64B | 70.2% |
| Token embedding | $128256 \times 4096$ | 525M | 6.5% |
| Output layer (untied) | $128256 \times 4096$ | 525M | 6.5% |
| Normalization | $65 \times 4096$ | ~270K | ≈ 0% |
| **Total** | | **~8.03B** | 100% |

This table explains quite a few architectural phenomena:

1. **The FFN takes 70%, so that is where MoE cuts**. The larger the model, the higher the FFN share — in Llama 3 405B the FFN accounts for 82% of the parameters within a block, while the embedding takes only 1%. To add capacity without adding compute, the most cost-effective move is to make the FFN sparse.
2. **Attention has few parameters but dominates long-context cost**. Parameter count is not compute: attention has only 17% of the parameters, but its $O(n^2)$ computation and its KV cache, which grows linearly with length, are the bulk of inference cost at long context. So the direction of attention's redesign is "save cache, save compute" (GQA, MLA, sparse attention), not save parameters.
3. **The embedding layer only matters in small models**. At 8B it is 13%; at 405B only 1% remains, which explains why weight tying mainly appears in small models.
4. **The ratio of width to depth**. From Llama 3 8B to 405B, the width grows from 4096 to 16,384 and the number of layers from 32 to 126, with the width-to-depth ratio staying between 100 and 130. Deeper is more expressive but has more serial steps; wider is more hardware-friendly; mainstream models all strike a balance around here.

Shifting the view to recent frontier models, the same parameter ledger can be seen pushed to the extreme in different directions (configurations taken from each model's public config and Raschka's architecture gallery):

| Model (release year) | Total / active | Layers | Attention | FFN / MoE | Context |
| --- | --- | ---: | --- | --- | ---: |
| Llama 3.1 405B (2024) | 405B / 405B | 126 | GQA (128 Q / 8 KV) | SwiGLU, $d_{ff}=53{,}248$ | 128K |
| Qwen3.5-27B (2026) | 27B / 27B | 64 | 3:1 hybrid (Gated DeltaNet + gated attention) | SwiGLU, $d_{ff}=17{,}408$ | 262K |
| Qwen3.5-397B-A17B (2026) | 397B / 17B | 60 | 3:1 hybrid (Gated DeltaNet + gated attention) | 512 experts, top-10 + 1 shared | 262K / 1M |
| DeepSeek-V4-Pro (2026) | 1.6T / 49B | 61 | CSA/HCA + mHC | 384 experts, top-6 + 1 shared | 1M |
| DeepSeek-V4.1-Flash (2026) | 552B + 196B Engram / 8B–16B | 20 + 20 (enc/dec) | CSA2 / SWA | Sparse MoE | 1M |
| Kimi K3.1 Pro (2026) | 2.8T / 104B | 93 | KDA + gated DSA (69 + 24) | 896 experts, top-16 + 2 shared | 1M |
| GLM-5.4 (2026) | 744B / 40B | 78 (middle 28 layers looped twice) | MLA + DSA | 256 experts, top-8 + 1 shared | 1M |
| MiniMax M4 (2026) | 2.74T / 66B | 68 | MSA2 | 384 experts, top-4 + 1 shared | 1M |

Qwen4-35B-A3B at the end of 2026 (35B / 3B, 40 layers, 3:1 Gated DeltaNet + Qwen Sparse Attention, 256 experts top-8 + 1 shared, 1M) also continues this route of high sparsity and hybrid attention.

A few trends are clear: total parameters have entered the trillion scale (Kimi K3.1 Pro 2.8T, MiniMax M4 2.74T, DeepSeek-V4-Pro 1.6T), while active parameters range from a few B to over a hundred B; layer counts are generally lower than in the dense era's Llama 3.1 405B (126 layers), with capacity coming mainly from the number of experts, sparse attention, and looped layers; attention has shifted from GQA/MLA toward linear attention, sparse attention, and hybrid architectures, and context is uniformly moving toward 1M. Dense models and MoE are not substitutes for each other — Llama 3.1 405B and Qwen3.5-27B still represent the dense route; it is just that the new flagships of 2026 are almost all MoE or hybrid architectures.

Incidentally, the compute for a dense model to generate one token is about "2 × parameter count" floating-point operations (about 16 GFLOPs for an 8B model), so in dense models "parameter count" and "compute" are almost synonyms — what MoE breaks is exactly this binding.

### Training and Inference Parameter Counts

Strictly speaking, a model has only one parameter count $P$; what we call the "training parameter count" and the "inference parameter count" describe how the same $P$ is converted into memory and compute at different stages. Laying out the easily confused conventions together:

| Convention | Meaning | Dense model | MoE model |
| --- | --- | --- | --- |
| Total parameters $P_{\text{total}}$ | Sum of all weights; determines the size of weight memory and optimizer state | 8B | 671B |
| Active parameters $P_{\text{act}}$ | The portion of weights each token actually passes through; determines compute per token | Equal to total | 37B |
| Inference compute per token | One forward pass | $2P$ | $2P_{\text{act}}$ |
| Training compute per token | One forward pass plus one backward pass | $6P$ | $6P_{\text{act}}$ |

The 2 and 6 in the per-token compute come from the floating-point operation count of matrix multiplication: in the forward pass each weight participates in one multiplication and one addition, about $2P$ floating-point operations; backpropagation additionally computes gradients with respect to the input activations and the weights, about $2P$ each, about $4P$ in total, so training is $2P+4P=6P$, exactly 3 times inference. MoE replaces $P$ with the $P_{\text{act}}$ that each token actually passes through. These estimates exclude the $O(n^2)$ attention term.

Memory, on the other hand, has to be computed separately for each part ($b$ denotes bytes per number, 2 for bf16):

| Memory item | Training | Inference |
| --- | --- | --- |
| Weights | $P_{\text{total}} \times b_w$; about $2P_{\text{total}}$ bytes in bf16 | $P_{\text{total}} \times b_w$; likewise about $2P_{\text{total}}$ bytes (less after quantization) |
| Gradients | $P_{\text{total}} \times b_g$; about $2P_{\text{total}}$ bytes in bf16 | None |
| Optimizer state (AdamW) | fp32 master weights $4P_{\text{total}}$ bytes, first moment $4P_{\text{total}}$ bytes, second moment $4P_{\text{total}}$ bytes, $12P_{\text{total}}$ bytes in total | None |
| Activations and temporaries | $M_{\text{act}}$, growing with batch size, sequence length, and number of layers | $M_{\text{KV}} + M_{\text{temp}}$: KV cache + temporary activations and workspace |
| Typical total | $(2+2+4+4+4)P_{\text{total}} + M_{\text{act}} = 16P_{\text{total}} + M_{\text{act}}$ bytes | $P_{\text{total}} \times b_w + M_{\text{KV}} + M_{\text{temp}}$ |

The optimizer's master weights and the model's weights are two copies of the same set of parameters: the weights (bf16) are used for forward/backward, and the master weights (fp32) let the optimizer accumulate small updates, which are converted back to bf16 after the update; storing only bf16 weights would lose updates to rounding. Whether both copies are resident in GPU memory depends on the implementation: explicitly keeping bf16 weights avoids per-layer casts and is the basis of the $16P$ estimate above, a common practice in large-scale training; the pure AMP style keeps only the fp32 master weights and converts to bf16 per layer during the forward pass, but PyTorch's gradient dtype follows the parameter, so the gradients also become fp32, and $4+4+4+4$ is likewise 16 bytes per parameter — no memory is saved; moreover, the converted bf16 weights must be kept for the backward pass and are only released when the backward pass reaches that layer, so the peak is actually higher.

For MoE models, $P_{\text{total}}$ in the table should be replaced with the sum of all expert weights: during training, the weights, gradients, and optimizer state of all experts must be stored, just spread across different cards through expert parallelism; during inference, all experts must likewise stay resident, and only the per-token compute is computed according to $P_{\text{act}}$.

Three points to expand:

1. **The training bill is far more than weights.** Beyond the weights, every parameter also needs gradients, optimizer state, and fp32 master weights, plus activations that grow with batch × sequence length; inference has no gradients or optimizer, only weights plus the KV cache. See the next subsection for the details of how to compute this.
2. **MoE memory follows total parameters, compute follows active parameters.** During training all experts must be updated, so optimizer state and weight memory are computed according to $P_{\text{total}}$, but each token's forward/backward pass only goes through the selected experts, so compute is computed according to $P_{\text{act}}$. The same holds at inference: DeepSeek-V3 computes only 37B per token but must keep all 671B of weights resident — MoE saves compute, not memory, and this holds at both the training and inference ends.
3. **Modules that exist in training but not necessarily at inference.** For example, DeepSeek-V3's MTP module can be discarded at inference or kept as a draft model for speculative decoding; weight tying, meanwhile, makes the total parameter count smaller by one $Vd$. When reporting parameter counts, these conventions should be stated.

So when estimating resources, two rules of thumb apply: **memory follows total parameters × bytes per parameter (plus gradients, optimizer, and activations for training); compute follows the parameters each token passes through — $P$ for dense models, $P_{\text{act}}$ for MoE — and training is about 3 times inference (6P vs 2P).**

### The GPU Memory Ledger for Training and Inference

Expanding the previous rule of thumb, the memory for training and inference can be written respectively as:

$$
M_{\text{infer}} \approx \underbrace{P_{\text{total}} \cdot b_w}_{\text{weights}} + \underbrace{M_{\text{KV}}}_{\text{cache}} + \underbrace{M_{\text{temp}}}_{\text{temporary activations/workspace}}
$$

$$
M_{\text{train}} \approx \underbrace{P_{\text{total}}\cdot(b_w + b_g + b_{\text{master}} + b_m + b_v)}_{\text{weights, gradients, and optimizer state}} + \underbrace{M_{\text{act}}}_{\text{saved activations}} + \underbrace{M_{\text{buffer}}}_{\text{communication and workspace}}
$$

**Inference.** $b_w$ is the number of bytes per parameter (2 for bf16, 1 for FP8, about 0.5 for INT4). For MHA/GQA,

$$
M_{\text{KV}} = 2 \times L \times h_{kv} \times d_{head} \times n_{\text{ctx}} \times B \times b_{kv}
$$

where $B$ is the number of concurrent requests, $n_{\text{ctx}}$ is the context length, and $b_{kv}$ is the number of bytes per KV element; MLA replaces the per-layer, per-token cache with a low-rank latent vector ($512 + 64 = 576$ numbers for DeepSeek-V3). $M_{\text{temp}}$ is small during decode (each request computes only one new token), but during prefill the entire prompt is processed at once and the peak is noticeably higher, which is commonly held down with chunked prefill.

**Training.** With bf16 mixed precision + AdamW (fp32 master weights and moments), $b_w + b_g + b_{\text{master}} + b_m + b_v = 2 + 2 + 4 + 4 + 4 = 16$ bytes per parameter, which is where the roughly 128 GB of static state for an 8B model comes from; inference has no gradients or optimizer, and the bf16 weights of an 8B model are only 16 GB.

**Activations.** This is the least fixed item in training memory. With FlashAttention, SwiGLU, and no gradient checkpointing, it can be estimated as the equivalent of 10–20 $d$-dimensional vectors per token per layer:

$$
M_{\text{act}} \approx c \cdot L \cdot B \cdot n \cdot d \cdot b_a, \qquad c \approx 10\text{–}20
$$

Without FlashAttention, the $O(B L h n^2)$ attention matrices must also be added, which quickly gets out of hand at long sequence lengths; enabling gradient checkpointing saves only each layer's input and recomputes the intra-layer intermediates during the backward pass, usually reducing activation memory several-fold at the cost of about 20–30% extra compute. During MoE training only the selected experts produce FFN activations, but the weights, gradients, and optimizer state of all experts must stay resident, spread out by expert parallelism.

Plugging in two models (using $1\text{ GB}=10^9$ bytes, bf16):

- **Llama 3 8B**: inference weights about 16 GB; KV cache 128 KiB/token, about 1 GiB per request at 8K context and about 16 GiB per request at 128K, then multiplied by the number of concurrent requests $B$, so about 17–19 GB for a single 8K request and about 32–35 GB at 128K. Training static state about 128 GB, which does not fit on a single 80GB card and requires ZeRO/FSDP sharding; each card must also add about 5–11 GB of activations at 2048 tokens and batch=1 (lower with gradient checkpointing enabled).
- **DeepSeek-V3 (671B / 37B active)**: inference weights about 1.34 TB in bf16, about 671 GB in FP8; KV cache 68.6 KiB/token, about 8.6 GiB per request at 128K context. 37B determines the compute per token, but the memory still has to hold all 671B of weights, so even in FP8 multi-card expert parallelism is required. Training static state at 16 B/parameter is about 10.7 TB (it varies in practice with FP8 and optimizer precision), and with activations and communication added on top, it has to be spread across a large number of GPUs by expert parallelism, pipeline parallelism, and ZeRO.

Actual measurements usually require another 10–20% of overhead: the CUDA context, cuBLAS/cuDNN and NCCL workspaces, the PyTorch allocator's reserved memory and fragmentation, whether the large logits are materialized ($B \times n \times V$), and the KV cache's pre-allocation and block overhead all have to be counted. The practical order is to first compute the static items and the KV upper bound with the formulas, leave a margin, and then calibrate against measurements using `torch.cuda.max_memory_allocated()` / `memory_summary()`, Nsight, or the KV cache capacity printed by the inference framework at startup.

In one sentence: **training memory = total parameters × about 16–20 B + activations that grow with batch/sequence; inference memory = total parameters × bytes per weight + KV cache + a small amount of temporary activations.**

### Parameter Precision and Quantization

The parameter count answers "how many numbers"; precision answers "how many bytes each number takes." The same 8B model is 16 GB in bf16, 8 GB in fp8, and about 4 GB in int4 — the structure and parameter count have not changed at all; only the storage format has.

| Format | Bit width / bytes | Characteristics and common uses |
| --- | ---: | --- |
| FP32 | 32 bits / 4 bytes | 32-bit float; optimizer master weights, numerical accumulation |
| TF32 | 32-bit storage, 19 significant bits | fp32 matrix multiplication approximation on tensor cores, common in training |
| BF16 | 16 bits / 2 bytes | 8-bit exponent + 7-bit mantissa, same dynamic range as fp32 |
| FP16 | 16 bits / 2 bytes | 5-bit exponent + 10-bit mantissa, narrow range, requires loss scaling |
| FP8 | 8 bits / 1 byte | E4M3 / E5M2, requires scaling factors; supported on H100/B200 and others |
| INT8 | 8 bits / 1 byte | Integer with scale/zero-point; mainstream for inference quantization |
| INT4 / NF4 / MXFP4 | 4 bits / 0.5 byte | 4-bit packed, group-wise scaling; memory-constrained inference |

Mapping the items in the previous section's memory ledger onto precision:

| Memory/parameter item (corresponding to the previous section) | Training | Inference (default) | Optional after quantization |
| --- | --- | --- | --- |
| Weights $P_{\text{total}}\times b_w$ | bf16 (or fp16 + loss scaling); FP8 (E4M3) possible at very large scale | bf16 (or fp16) | FP8/INT8 (W8A8); INT4/NF4/MXFP4 weight-only quantization (W4A16, activations still bf16) |
| Gradients $P_{\text{total}}\times b_g$ | bf16 storage (accumulation in fp32) | None | None |
| Optimizer state (master weights, moments) | fp32 master weights and first/second moments (some implementations use bf16 state) | None | None |
| Activations $M_{\text{act}}$ / $M_{\text{temp}}$ | bf16 (or fp16); with FP8 training, linear-layer activations can drop to FP8 | bf16 (or fp16) | FP8/INT8 with W8A8; 4-bit activations require dedicated methods |
| KV cache $M_{\text{KV}}$ | Not persisted separately (K/V are part of the activations) | bf16 (or fp16) | FP8/INT8, or 4-bit more aggressively |
| Accumulation and sensitive layers | fp32 accumulation; embedding, normalization, router, and output layer stay fp32/bf16 | fp32 accumulation; embedding, output layer, and normalization stay high-precision | These sensitive parts usually keep high precision when quantizing |

Training defaults to bf16 mixed precision: weights and activations in bf16, with master weights, accumulation, and optimizer state kept in fp32; fp16 has higher precision but a narrow dynamic range and requires loss scaling. Very large-scale training can use FP8 (E4M3 + per-block scaling, as in DeepSeek-V3), but sensitive parts such as the embedding, normalization, and router still stay in high precision; INT8/INT4 are basically not used for training from scratch.

Inference defaults to bf16. When memory or bandwidth is constrained: dropping weights and activations together to FP8/INT8 (W8A8) requires hardware low-bit kernels, and 8-bit is usually nearly lossless; weight-only W4A16/W8A16 mainly saves memory and memory traffic, and 4-bit weights are more sensitive for math, code, and long context; the KV cache can be quantized separately with FP8/INT8. Decoding is memory-bandwidth-bound, so the gains from quantization are most obvious there; prefill and large batches are compute-bound, and are only faster when the hardware supports low-bit tensor cores. gpt-oss-120b was released with MoE weights in MXFP4 (4-bit microscaling float), which is why 117B total parameters fit on a single 80GB GPU.

Common quantization routes can be divided into four categories by "what is quantized" (PTQ is post-training quantization, QAT is quantization-aware training):

| Route | What is quantized | Representative methods | Notes |
| --- | --- | --- | --- |
| Weight-only quantization (PTQ) | Weights | GPTQ, AWQ, GGUF k-quants, NF4 | W4A16/W8A16; activations stay bf16, mainly saves memory and memory traffic |
| Weights and activations (PTQ) | Weights, activations | SmoothQuant, FP8 | W8A8; taps low-bit matrix multiplication throughput, requires hardware support |
| KV cache quantization | K, V cache | FP8 KV cache, KIVI | Cache halved or more, most direct benefit at long context |
| Quantization-aware training (QAT) | Simulated quantization during training | LLM-QAT, BitNet b1.58 | Sub-4-bit/ternary weights usually require retraining |

Granularity from per-tensor, per-channel to per-group (common group size 32–128): the finer, the more accurate, but the scaling parameters themselves also take about 0.1–0.5 bit/parameter. In practice, the embedding, output layer, normalization, router, and first and last layers usually keep high precision, and the FFN/expert weights are the main targets of compression.

Doing the math: a 671B model is about 1.34 TB in bf16, about 671 GB in fp8, about 336 GB at 4-bit; Llama 3 8B's 128K KV cache drops from 16 GiB in bf16 to 8 GiB in fp8. Precision is only a multiplier on memory; it does not change the model's size.

So the next time someone answers "how big is this model," at least three follow-up questions are needed: **total or active parameters? What precision are the weights and the KV cache? Training or inference?** Only by separating these conventions do numbers like 7B, 70B, and 671B become comparable.

## 9. Architecture Evolution

| Component | 2017: Original Transformer | 2024–2025: Mainstream practice | 2025–2026: New trends | Driving force of evolution |
| --- | --- | --- | --- | --- |
| Overall structure | Encoder–decoder | Decoder-only | Essentially unchanged | Unified training objective, efficient generation |
| Tokenization | BPE / WordPiece, ~32K | Byte-level BPE, 128K–262K | — | Compression rate, multilinguality |
| Positional encoding | Sinusoidal absolute positions | RoPE | RoPE in local layers + NoPE in global layers | Length extrapolation |
| Attention | MHA, global | GQA; MLA; sliding window interleaved | Linear attention / SSM hybrids; DSA, CSA sparse attention | KV cache and $O(n^2)$ |
| FFN | ReLU, $4d$ | SwiGLU / GeGLU; fine-grained MoE | Higher sparsity, hash routing | Decoupling compute from parameters |
| Residual | Single residual stream | Single residual stream | mHC multi-stream residuals | Training stability, expressiveness |
| Normalization | LayerNorm, Post-Norm | RMSNorm, Pre-Norm | Adding back Post-Norm (Sandwich), QK-Norm | Training stability |
| Output layer | Linear + softmax | Same as left, optional weight tying | Adding a multi-token prediction (MTP) module | Training signal, speculative decoding |

Below, a few trends not yet covered are filled in.

### Hybrid Architectures: Linear Attention and the Return of SSMs

The fundamental problem with attention is that it must **keep the complete history**. Linear attention and state space models (SSMs) take another path: compress the history into a **fixed-size state** and update it once per incoming token. This makes the computation $O(n)$ and the per-token state $O(1)$, so the KV cache no longer grows with length.

Mamba's "selective" mechanism makes the state update depend on the input content, and for the first time matched same-size Transformers at scale; but it has a fatal flaw — the state is **lossy compression**, and it falls short on tasks like "recalling a specific detail from earlier in the text." The delta rule family improved the update: instead of blindly accumulating, it first subtracts the old association before writing the new one, which amounts to "overwriting" rather than "piling up." Gated DeltaNet adds a learnable forget gate and a parallelizable chunked algorithm on top of this, and Kimi Delta Attention further refines the gating to the channel level.

The answer in practice is **hybrid**: most layers use linear attention, while a few global softmax attention layers are kept for precise retrieval.

- Qwen3-Next (2025) and Qwen3.5 (2026): 3:1, every 3 layers of Gated DeltaNet paired with 1 layer of gated attention;
- Kimi Linear (2025): 3:1, every 3 layers of Kimi Delta Attention paired with 1 layer of MLA;
- NVIDIA Nemotron 3: mostly Mamba-2, with only a few GQA layers kept.

An empirical ratio has surfaced: **keeping global attention in about 1/4 of the layers is enough**. But it has not been one-sided: linear layers are hard to parallelize during prefill the way attention can, and a fixed state is also inconvenient for prefix caching. The MiniMax M2 series deliberately stuck with full-attention GQA + QK-Norm, with neither sliding windows nor linear layers. The architecture debate is far from over.

### Multi-Token Prediction (MTP)

The standard objective only predicts the next token at each position. MTP, on top of the backbone predicting $t+1$, attaches a small module that continues to predict $t+2$ and beyond, yielding an extra supervision signal during training. DeepSeek-V3 uses one MTP module, and at inference time this module happens to serve as a "draft model" for speculative decoding, verifying multiple tokens per forward pass. According to Raschka's architecture gallery, GLM-4.5, MiniMax M2.5, Step 3.5, and others have also adopted MTP.

### Multimodality: Grown on the Same Skeleton

Vision-language models have not overturned the above structure: an image first passes through an independent vision encoder (usually a ViT), then a projection layer (a few MLP layers or cross-attention) maps it into vectors of the same dimension as text tokens, which are directly concatenated into the token embedding sequence and fed into the LLM. The LLM itself is untouched — and this is precisely the scalability of the decoder-only + tokenization architecture.

## 10. Summary

Back to the original question. The neural network of a large language model consists of these parts:

1. The tokenizer cuts text into tokens, and the **token embedding** turns the discrete tokens into vectors;
2. **Positional encoding** (RoPE) injects order information;
3. $L$ **Transformer blocks**, each containing: **self-attention** moving information between tokens, and a **feed-forward network** processing and storing knowledge per token, both connected into the same residual stream through **residual connections** and kept stable by **normalization**;
4. The **output layer** projects the final vectors back onto the vocabulary, giving the probability of the next token.

The skeleton is unchanged; what changes is each part, and almost all of the changes can be attributed to three main threads:

- **Trainability**: Post-Norm → Pre-Norm → RMSNorm → QK-Norm → Sandwich Norm → mHC, all the way providing a safety net for deeper, larger networks;
- **Inference efficiency**: MHA → GQA → MLA → sliding window / sparse attention → linear attention hybrids, all the way lightening the load of the KV cache and $O(n^2)$;
- **Decoupling capacity from compute**: dense FFN → MoE, letting "how much the model knows" and "how much is computed per token" scale separately.

Beyond structure, the parameter count itself also has several ledgers: total versus active parameters, the memory composition of training versus inference, bf16 versus FP8/INT4. To evaluate how much memory and compute a model will take, first confirm which convention is being used.

Finally, a cheat sheet. The next time you open any model's `config.json`, you can use it to build the architecture in your head (values are still Llama 3 8B):

```yaml
vocab_size: 128256          # V      rows of the token embedding and output layer
hidden_size: 4096           # d      width of the residual stream, unchanged from start to finish
num_hidden_layers: 32       # L      number of Transformer blocks
intermediate_size: 14336    # d_ff   intermediate dimension of the FFN
num_attention_heads: 32     # h      number of query heads
num_key_value_heads: 8      # h_kv   number of KV heads: equal to h is MHA, equal to 1 is MQA, in between is GQA
rope_theta: 500000.0        # RoPE base, related to context length
tie_word_embeddings: false  # whether the output layer shares weights with the token embedding
```

## References

Architecture details of the various models from late 2025 through 2026 mainly reference the [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery) maintained by Sebastian Raschka, cross-checked against official technical reports where possible; the classic papers for each component are listed below by topic.

**Overview and Surveys**

- Vaswani et al., 2017. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Brown et al., 2020. [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- Dubey et al., 2024. [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
- Gemma Team, 2025. [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786)
- Yang et al., 2025. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- Kaplan et al., 2020. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361); Hoffmann et al., 2022. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

**Tokenization and Token Embeddings**

- Sennrich et al., 2016. [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (BPE)
- Press & Wolf, 2016. [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) (weight tying)

**Positional Encoding**

- Su et al., 2021. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Press et al., 2022. [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) (ALiBi)
- Kazemnejad et al., 2023. [The Impact of Positional Encoding on Length Generalization in Transformers](https://arxiv.org/abs/2305.19466) (NoPE)
- Chen et al., 2023. [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595); Peng et al., 2023. [YaRN](https://arxiv.org/abs/2309.00071)

**Attention**

- Shazeer, 2019. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (MQA)
- Ainslie et al., 2023. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- DeepSeek-AI, 2024. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) (MLA)
- Olsson et al., 2022. [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895); Michel et al., 2019. [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650)
- Jiang et al., 2023. [Mistral 7B](https://arxiv.org/abs/2310.06825) (sliding window); Beltagy et al., 2020. [Longformer](https://arxiv.org/abs/2004.05150)
- Xiao et al., 2023. [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)
- Dao et al., 2022. [FlashAttention](https://arxiv.org/abs/2205.14135); Kwon et al., 2023. [Efficient Memory Management for LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- DeepSeek-AI, 2025. [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) (DSA)
- DeepSeek-AI, 2026. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) (CSA / HCA / mHC)

**Linear Attention and SSMs**

- Katharopoulos et al., 2020. [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
- Gu & Dao, 2023. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752); Dao & Gu, 2024. [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (Mamba-2)
- Schlag et al., 2021. [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174) (delta rule)
- Yang et al., 2024. [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)
- Kimi Team, 2025. [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)
- AI21, 2024. [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887)

**Feed-Forward Networks and MoE**

- Shazeer, 2020. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (SwiGLU)
- Geva et al., 2021. [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)
- Meng et al., 2022. [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) (ROME)
- Shazeer et al., 2017. [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538); Fedus et al., 2021. [Switch Transformers](https://arxiv.org/abs/2101.03961)
- Jiang et al., 2024. [Mixtral of Experts](https://arxiv.org/abs/2401.04088)
- Dai et al., 2024. [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)
- Wang et al., 2024. [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)
- DeepSeek-AI, 2024. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

**Residuals and Normalization**

- He et al., 2015. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Elhage et al., 2021. [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- Zhu et al., 2024. [Hyper-Connections](https://arxiv.org/abs/2409.19606); DeepSeek-AI, 2025. [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)
- Ba et al., 2016. [Layer Normalization](https://arxiv.org/abs/1607.06450); Zhang & Sennrich, 2019. [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- Xiong et al., 2020. [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- Henry et al., 2020. [Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245); Zhai et al., 2023. [Stabilizing Transformer Training by Preventing Attention Entropy Collapse](https://arxiv.org/abs/2303.06296)

**Precision and Quantization**

- Dettmers et al., 2022. [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339); Dettmers et al., 2023. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NF4)
- Frantar et al., 2023. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- Lin et al., 2023. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- Xiao et al., 2022. [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)
- Liu et al., 2023. [LLM-QAT: Data-Free Quantization Aware Training for Large Language Models](https://arxiv.org/abs/2305.17888); Ma et al., 2024. [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) (BitNet b1.58)
- Liu et al., 2024. [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)

**Training Objectives**

- Gloeckle et al., 2024. [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)
