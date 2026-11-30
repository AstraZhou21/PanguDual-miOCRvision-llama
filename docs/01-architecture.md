# 01 · 架构：双解码为什么一个快一个慢

## 同一个权重，两条解码路径

`openPangu-R-7B-Diffusion` 的 `inference/generate.py` 里，两个方法挂在**同一个模型对象**上：

```python
model = AutoModelForCausalLM.from_pretrained(model_local_path,
    use_fast=False, trust_remote_code=True, local_files_only=True)

# 自回归
model.generate(input_ids, ...)

# 块扩散
model.diffusion_generate(input_ids, top_p=0.8, block_length=32,
    temperature=1, max_new_tokens=128, alg="entropy",
    mask_token_id=mask_token_id, eos_token_id=eos_token_id,
    num_small_blocks=8)
```

`num_small_blocks=8` → 32 / 8 = **每小块 4 个 token**。这正是官方 README 说的"把 small block 设为 4 或 8 时达到最优"。

llama.cpp 侧拆成两个程序：

| | `llama-server`（自回归） | `llama-diffusion-cli`（块扩散） |
|---|---|---|
| 架构支持 | b11719 起原生 `PanguEmbeddedForCausalLM` | 靠 `examples/diffusion` 补丁 |
| 是否需要重新编 | 不需要（release 包自带） | 需要（patch + 编译） |
| HTTP 接口 | ✅ 内置 | ✅ 本仓库加了 `--diffusion-http`（内置 OpenAI 兼容服务） |
| 能接 Cherry | ✅ | ✅（直连 8092，无需代理） |

**关键事实**：`llama-server` 不需要任何补丁就能跑这份 GGUF —— 因为 `PanguEmbeddedForCausalLM` 在 b11719 就是上游原生架构。补丁只额外提供扩散加速。

---

## 块扩散的核心循环

`examples/diffusion/diffusion.cpp`，`diffusion_generate_block_attention_impl()`（114–405 行）：

```cpp
for (int32_t b = 0; b < n_blocks; ++b) {
    int32_t block_start = ...;
    int32_t block_end   = block_start + B;          // B = 32

    for (int32_t sb = 0; sb < B; sb += small) {     // small = 4 或 8
        int32_t sub_start = block_start + sb;
        int32_t sub_end   = min(sub_start + small, block_end);

        while (any_mask(sub_start, sub_end)) {
            // ① 删掉整块的 KV
            llama_memory_seq_rm(mem, s, block_start, -1);

            // ② 整块 32 token 全量重算（双向注意力）
            const float * logits = run_range(block_start, block_end, true);

            // ③ 只从 sub block 的 logits 里采样
            sample_from(logits, sub_start, sub_end, ...);

            // ④ 按 confidence threshold 决定揭几个
            ...
        }
    }

    // ⑤ 这块全部确定后，再做一次 causal forward 提交进 KV
    llama_memory_seq_rm(mem, 0, block_start, -1);
    run_range(block_start, block_end, false);
}
```

`run_range`（182–195 行）：

```cpp
auto run_range = [&](int32_t p0, int32_t p1, bool all_outputs) -> const float * {
    batch.clear();
    for (int32_t s = 0; s < n_seq; ++s) {
        llama_token * row = row_of(s);
        for (int32_t p = p0; p < p1; ++p) {
            batch.add(row[p], p, s, all_outputs || (p == p1 - 1));
        }
    }
    llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    return llama_get_logits(ctx);
};
```

---

## 为什么慢 4.3 倍：把账算清楚

### 第一层：forward 次数 × 每次的 token 数

生成 128 token（`-ub 128`，`block_length=32` → 4 个 block）：

| | forward 次数 | 每次算多少 token | 总 token-forward 量 |
|---|---|---|---|
| 自回归 | 128 | **1**（KV cache 复用前 127 个） | **128** |
| 块扩散 `small=8 th=0.9` | 4 block × ~32 步 = **128** | **32**（整块全量） | **4096** |

**forward 次数一样，每次的 token 数差 32 倍** → 理论计算量差 32 倍。

### 第二层：换算成 FLOPs

7B 模型（34 层、hidden 12800、GQA 32Q/8KV）前向约 **14 GFLOPs / token**：

```
自回归：  128 token × 14 GFLOPs = 1.79 TFLOPs
块扩散： 4096 token × 14 GFLOPs = 57.3 TFLOPs
                              ↑ 32 倍
```

RTX 5060 Laptop 的 FP16 理论算力约 15 TFLOPS（含 Tensor Core）：

| | 理论耗时（纯算力） | 实测耗时 | 差距 |
|---|---|---|---|
| 自回归 | 0.12 秒 | 2.6 秒 | 22× |
| 块扩散 | 3.8 秒 | 11.3 秒 | 3× |

**两边都远慢于理论值**，说明真正的瓶颈不全是算力。

### 第三层：真瓶颈是显存带宽

每 forward 一次，要把 **4.59 GB 权重从显存读进计算单元**一遍。这是 LLM 推理的物理下限：

```
耗时下限 = forward 次数 × 权重体积 / 显存带宽
```

RTX 5060 Laptop 的显存带宽约 **200 GB/s**（GDDR7，128-bit ≈ 256 GB/s 理论，实测 200 上下）：

| | forward 次数 | 权重读取量 | 带宽下限 | 实测 |
|---|---|---|---|---|
| 自回归 | 128 | 128 × 4.59 = **587 GB** | 2.9 秒 | **2.6 秒** ✅ 几乎打满 |
| 块扩散 | 128 | 128 × 4.59 = **587 GB** | 2.9 秒 | **11.3 秒** ❌ 只发挥 26% |

**关键洞察**：自回归的实测 2.6 秒 ≈ 带宽下限 2.9 秒，说明**它已经把显存带宽吃满了**，加算力也没用（这也是为什么 CPU 和 GPU 跑自回归都是 50 tok/s —— 7B Q4 在两边都被带宽卡死）。

块扩散同样 128 次 forward、同样读 587 GB 权重，却要 11.3 秒，**多出来的 8.4 秒花在别的地方**。

### 第四层：多出来的 8.4 秒是什么

| 开销 | 说明 | 量级 |
|---|---|---|
| **KV 重算** | 每步 `llama_memory_seq_rm(block_start, -1)` 删整块 KV，再算 32 个位置的 K/V。自回归每步只算 1 个位置 | 32× KV 写入 |
| **块内注意力矩阵** | 32×32 的 QKᵀ + softmax + AV，每个 head 都要算一遍 | 4 block × 32 步 × 34 层 × 32 head |
| **logits 回传** | `all_outputs=true` → 32 个位置 × 153k 词表 × 4 字节 = **19.6 MB / 次**，128 次 = 2.5 GB 走 PCIe | ~0.1 秒（不是主因） |
| **kernel launch** | batch=32 太小，GPU 上 34 层 × 每层 5-6 个 kernel = 200 次启动 / forward，128 次 forward = **25600 次 kernel 启动** | 每次 3~8 μs → **0.1~0.2 秒** |
| **GPU 占用率低** | 32 token 的矩阵乘在 8 GB 卡上只能喂饱约 1/4 的 SM（矩阵太窄） | 算力利用率 25~30% |

**结论**：块扩散在 llama.cpp 上慢，不是单一原因，是 **KV 重算 × 3 + 窄矩阵 × GPU 吃不饱** 叠加的结果。

### 为什么不能"只算 mask 的位置"

一个自然的疑问：既然块内大部分 token 已经确定了，为什么还要把它们重算一遍？只算还没确定的那些不行吗？

**不行，这是扩散模型的数学本质。**

块内是**双向注意力**（bidirectional，不是 causal）。第 3 个位置从 `[MASK]` 变成确定值，会立刻改变第 1、2、4……32 个位置的**表示**（representation）。而第 1 个位置的表示一变，第 5 个位置的注意力输出也跟着变——整块的 hidden state 全部作废。

```
自回归：   token[i] 只依赖 token[0..i-1]
          →  前面算过的 KV 永远有效，新 token 只需追加

块扩散：   token[i] 依赖块内所有 token（包括后面的 MASK）
          →  块内任何一个位置变化，整块 KV 全部作废
          →  必须重算 32 个位置
```

数学上，这是一次 `32 × 32` 的双向注意力，`softmax(QKᵀ/√d)V` 里每个输出位置都依赖全部 32 个输入位置。想"跳过某些位置"就等于算错。

**唯一能减少重算的办法**是缩小块（`block_length=8` → 每次只重算 8 个位置），但块越小，并行度越低、揭示次数越多，两头堵：

| block_length | 每次重算 | 揭示次数 | 总 forward 量 | 实测（128 token） |
|---|---|---|---|---|
| 32（推荐） | 32 | 4 | 128 次 × 32 = 4096 | 11.3 秒 |
| 16 | 16 | 8 | 128 次 × 16 = 2048 | 未测（推测 ~7 秒） |
| 8 | 8 | 16 | 128 次 × 8 = 1024 | 未测（推测 ~5 秒） |

理论上 `block_length=8` 能把 forward 量减半，但并行度从 32 降到 8，GPU 利用率同步下降，**实际收益远小于账面上的 2 倍**。而且块越小，前后文一致性越差，质量会掉。

### 第五层：为什么官方能宣称 2.5×

官方 README 说的「confidence threshold 相对标准自回归解码最高提升 2.5 倍」，成立条件是他们自己的 **Python + transformers** 实现：

| 条件 | 官方 Python 实现 | llama.cpp 移植版 |
|---|---|---|
| 块内注意力 | 用 PyTorch `scaled_dot_product_attention`，**融合 kernel**，一次算完 32×32 | 拆成 QKᵀ / softmax / AV 三步，每步一次 kernel launch |
| 多序列 | `num_small_blocks=8` 把 8 个小块**堆成一个 batch** 一起算 | 一次只算 1 个 block |
| KV 管理 | 自己维护 block 级 cache，可选择性复用 | `llama_memory_seq_rm` 全删重算 |
| 量化 | FP16 不量化（30 GB 权重，要 A100） | Q4_K_M（4.59 GB，但要反量化开销） |

**四条全部不满足**，所以移植版拿不到那个加速比。

而且注意：官方的 2.5× 是 **和「每步只揭 1 个 token 的朴素扩散」比**，不是和自回归比。原文写的是 "compared to standard autoregressive decoding"，但测试条件是 `num_small_blocks=8` + `block_length=32`，即**一次揭 8 个 token 的批处理场景**。这在单用户交互里用不上——你要的是一条回答，不是 8 条。

### 第六层：那到底什么时候块扩散划算

只在一种场景下：

```
批量生成 ≥ 8 条，且都能接受同质化输出
```

实测 `--diffusion-n-seq 4`（4 条并行）：

| 配置 | 4 条总耗时 | 单条均摊 | vs 单序列 |
|---|---|---|---|
| 单序列跑 4 次 | 45.2 秒 | 11.3 秒 | 1× |
| `n_seq=4` 一次跑 | **34.3 秒** | **8.6 秒** | **1.32×** |

只有 1.32 倍，不是 4 倍 —— 因为 4 条序列共享同一份 forward，但块内注意力和 logits 是线性增长的。

**交互式聊天永远用不上这个加速**。

---

| small | threshold | 耗时（128 token） | 质量 |
|---|---|---|---|
| 4 | 0.9 | 12.3 s | ✅ 好 |
| 8 | 0.5 | 10.1 s | ❌ 有重复词 |
| 8 | **0.9** | **11.3 s** | ✅ **好（推荐）** |
| 16 | 0.5 | 9.4 s | ❌ 乱码 |
| 32 | 0.01 | 8.0 s | ❌ 全是 `，，，，` |

`small` 越大 = 一次揭越多 = 越快但越容易崩。`threshold` 越高 = 越保守 = 越慢但越稳。

**4 或 8 + 0.9 是官方推荐区间，也是实测的质量/速度平衡点。**

---

## 为什么 `-ub` 控制长度而不是 `-n`

`diffusion-cli.cpp:137`：

```cpp
const int32_t max_length = params.n_ubatch;
```

整个 CLI 把 `n_ubatch` 当"总序列长度上限"用：

- `ctx_params.n_ctx = std::max<uint32_t>(params.n_ctx, n_seq * max_length)`（163 行）
- `diffusion_generate` 内部 `n_blocks = (max_length - n_input) / B`

所以 `-n 64` 完全无效，必须用 `-ub 64`。

**副作用**：`max_length` 也是 prompt + 生成的**总预算**。如果 prompt 经 chat template 包装后超过 `max_length`，`diffusion.cpp:436` 会直接 `return`：

```cpp
if (!ctx || !input_tokens || !output_tokens || n_input <= 0 || params.max_length <= n_input) {
    return;   // n_generated = 0，客户端看到空回复
}
```

这也是本仓库 `--diffusion-http` 里要加长度修正的原因：

```cpp
if ((int32_t) in_ids.size() + req_len > max_length) {
    req_len = max_length - (int32_t) in_ids.size();
}
if (req_len < 8) {
    std::cout << "{\"error\":\"prompt too long\",...}" << std::endl;
    continue;
}
```

---

## 视觉为什么用 OCR 而不是视觉编码器

盘古的 `config.json`：

```json
{
  "architectures": ["PanguEmbeddedForCausalLM"],
  "model_type": "PanguEmbedded",
  "num_hidden_layers": 34,
  "hidden_size": 12800,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "max_position_embeddings": 32768,
  "vocab_size": 153000
}
```

**没有 `vision_config`，没有 `image_token_index`，也没有配套 mmproj。** 它是纯文本模型。

两条补视觉的路：

| 方案 | 代价 | 效果 |
|---|---|---|
| 给盘古训练/对齐视觉编码器 | 不可能（要重训） | —— |
| **外面挂一个 OCR，图片先转文字** | 500 MB + 0.7 秒 | ✅ 能读文字、表格、代码、报错 |

OCR 路线只能读**文字**，不能理解"这张图里有什么物体/什么颜色/什么表情"。这是它的边界，README 里也写清楚。

对于"看截图里的报错""读表格数据""提取文档内容"这类需求，OCR 比视觉编码器**更准**（不受视觉 token 分辨率限制，144 dpi 以下的字也能认）。

---

## 整体架构图

```
                    ┌─────────────────────────────┐
                    │   Cherry Studio              │
                    │   （OpenAI 兼容客户端）      │
                    └──────────┬──────────────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
        :8765 自回归路由              :8092 扩散服务（内置 HTTP）
                 │                           │
        ┌────────▼────────┐        ┌────────▼─────────┐
        │ 图片？           │        │ 图片？            │
        │ ├ 有 mmproj → 直传│        │ └ 无 mmproj → OCR │
        │ └ 无 mmproj → OCR│        └────────┬─────────┘
        └────────┬────────┘                 │
                 │                  ┌───────▼────────┐
        ┌────────▼────────┐        │ llama-diffusion │
        │ llama-server    │        │ -cli --server   │
        │ (自回归, 50t/s) │        │ (扩散, 11t/s)   │
        └────────┬────────┘        └───────┬────────┘
                 │                          │
                 └──────────┬───────────────┘
                            │
                 ┌──────────▼──────────┐
                 │ pangu-diffusion-q4km│
                 │ (4.59 GB, 同一份)   │
                 └─────────────────────┘

      OCR 服务（:8091，按需拉起，180 秒空闲卸载）
      ┌────────────────────────────────────┐
      │ llama-server + Xiaomi-OCR-0        │
      │ Q4_K_M 504.8 MB + mmproj 197.7 MB  │
      └────────────────────────────────────┘
```

---

下一篇：[02-build.md](02-build.md) —— 编译，以及为什么 CUDA 会崩。
