# PanguDual-miOCRvision-llama

给 **openPangu-R-7B-Diffusion** 在 llama.cpp 上做两件事：

1. **双解码**——同一份 GGUF，既能走标准自回归（`llama-server`，快、能接任何 OpenAI 客户端），也能走块扩散（`llama-diffusion-cli`，官方标称的 dLLM 解码路径）。
2. **视觉补全**——盘古是纯文本模型（`has_vision_config: false`）。这里用 **Xiaomi-OCR-0** 做图片预处理：请求里带图就先 OCR 成文字再喂给盘古。**OCR 不注册成模型**，客户端下拉框里看不到它，纯文本模型也能"看图"。

目标场景：单卡 8 GB 级显存，Windows + MSVC + Vulkan。

---

## 为什么叫"Dual"

`openPangu-R-7B-Diffusion` 官方仓库里 `inference/generate.py` 揭示的真相是：**同一个模型对象有两个方法**。

```python
model = AutoModelForCausalLM.from_pretrained(...)

# 路径 1：标准自回归
model.generate(input_ids, ...)

# 路径 2：块扩散
model.diffusion_generate(input_ids, top_p=0.8, block_length=32,
    temperature=1, max_new_tokens=128, alg="entropy",
    mask_token_id=mask_token_id, eos_token_id=eos_token_id,
    num_small_blocks=8)
```

llama.cpp 侧对应两个程序：

| 解码方式 | 程序 | 是否需要补丁 | 用途 |
|---|---|---|---|
| 自回归 | `llama-server` | ❌ 不需要（b11719 起原生支持 `PanguEmbeddedForCausalLM`） | 日常对话、工具调用、接 Cherry Studio |
| 块扩散 | `llama-diffusion-cli` | ✅ 需要 `patch/pangu-diffusion-llamacpp.patch` | 实验性、批处理、填充/改写 |

**同一份 `pangu-diffusion-Q4_K_M.gguf`（4.59 GB），两种跑法。**

---

## 实测数据（Vulkan 后端 / Q4_K_M）

prompt：`你好，请用一句话介绍你自己。`，`temp=0`。

| 方式 | 生成 128 token 耗时 | 速度 | 质量 |
|---|---|---|---|
| 自回归 CPU（12 线程） | 2.6 s | 50.7 tok/s | 好 |
| 自回归 GPU（`-ngl 99`） | 2.6 s | 49.9 tok/s | 好 |
| 块扩散 CPU（`steps=32`） | 82 s | ~1.55 tok/s | 好 |
| 块扩散 GPU（默认每步揭 1 个） | 26.6 s | 4.8 tok/s | 好 |
| **块扩散 GPU `small=4 th=0.9`** | **12.3 s** | **10.4 tok/s** | **好** |
| **块扩散 GPU `small=8 th=0.9`** | **11.3 s** | **11.3 tok/s** | **好** |
| 块扩散 GPU `small=16 th=0.5` | 9.4 s | 13.6 tok/s | ❌ 乱码 |
| 块扩散 GPU `small=32 th=0.01` | 8.0 s | 16 tok/s | ❌ 全是逗号 |

**结论**：即使上了 GPU，llama.cpp 的块扩散实现仍比自回归慢 **4.3 倍**。

> 注：`-c 32768 -ctk q8_0 -ctv q8_0` 下实测加载后显存 **6.8 GB / 8.2 GB**，这就是模型原生的 32K 上下文。

### 这 4.3 倍是怎么来的

完整分析见 [docs/01-architecture.md](docs/01-architecture.md)，这里是四层递进的核心数字：

**① 计算量差 32 倍**

```
自回归：  128 次 forward × 1 token  =   128 token-forward
块扩散：  128 次 forward × 32 token =  4096 token-forward
```

**② 换成 FLOPs，两边都远慢于理论值**

| | 计算量 | 理论耗时（15 TFLOPS） | 实测 |
|---|---|---|---|
| 自回归 | 1.79 TFLOPs | 0.12 秒 | 2.6 秒 |
| 块扩散 | 57.3 TFLOPs | 3.8 秒 | 11.3 秒 |

**③ 真瓶颈是显存带宽，不是算力**

每 forward 一次要把 4.59 GB 权重从显存读一遍，这是物理下限：

```
耗时下限 = forward 次数 × 权重体积 / 显存带宽(200 GB/s)
         = 128 × 4.59 GB / 200 GB/s = 2.9 秒
```

| | 带宽下限 | 实测 | 发挥 |
|---|---|---|---|
| 自回归 | 2.9 秒 | **2.6 秒** | ✅ 100% 打满 |
| 块扩散 | 2.9 秒 | **11.3 秒** | ❌ 只有 26% |

**自回归的 2.6 秒 ≈ 带宽下限**，这解释了一个反直觉现象：**CPU 和 GPU 跑自回归都是 50 tok/s**——7B Q4 在两边都被带宽钉死，加算力没用。

块扩散读的权重体积**完全一样**，却要 11.3 秒，多出来的 8.4 秒花在：

| 开销 | 量级 |
|---|---|
| KV 重算（每步删整块再算 32 个位置，自回归只算 1 个） | 32× KV 写入 |
| 块内注意力矩阵（34 层 × 32 head × 32×32） | — |
| logits 回传（32 × 153k × 4B = 19.6 MB/次，共 2.5 GB 走 PCIe） | ~0.1 秒 |
| kernel 启动（25600 次，batch=32 喂不饱 GPU） | 0.1~0.2 秒 |
| GPU 占用率仅 25~30%（矩阵太窄） | — |

**④ 为什么不能"只算还没确定的位置"**

块内是**双向注意力**：第 3 个位置从 `[MASK]` 变成确定值，会改变第 1、2、4……32 个位置的表示，整块 hidden state 全部作废。

```
自回归：  token[i] 只依赖 token[0..i-1]  →  KV 永远有效
块扩散：  token[i] 依赖块内所有 token    →  一处变，全块重算
```

这是扩散模型的数学本质，不是实现缺陷。

### 官方的 2.5× 为什么拿不到

| 条件 | 官方 Python 实现 | llama.cpp 移植版 |
|---|---|---|
| 块内注意力 | PyTorch SDPA 融合 kernel | 拆成 QKᵀ / softmax / AV 三步 |
| 多序列 | `num_small_blocks=8` 堆成 batch | 一次只算 1 block |
| KV 管理 | block 级按需复用 | `llama_memory_seq_rm` 全删重算 |
| 量化 | FP16（30 GB，要 A100） | Q4_K_M（有反量化开销） |

**四条全部不满足。**

另外注意：官方的 2.5× 是 **"confidence threshold 相对「每步只揭 1 token 的朴素扩散」"**，不是相对自回归。而且那个数字来自 8 条并行的批处理场景——单用户交互只要一条回答，用不上。实测 `n_seq=4` 的吞吐提升只有 **1.32 倍**（45.2 秒 → 34.3 秒），不是 4 倍。

### 参数速查

| 参数 | 说明 | 推荐值 |
|---|---|---|
| `-c N` | 上下文长度（也是 `max_length`，= prompt + 生成上限） | **32768** |
| `-ctk` / `-ctv` | KV cache 量化，`q8_0` 把 KV 显存砍半 | **q8_0** |
| `-ub N` | batch 大小（不再影响生成长度） | 512 |
| `--diffusion-block-length N` | 块大小 | **32** |
| `--diffusion-small-block N` | 块内并行粒度 | **4 或 8**（官方推荐） |
| `--diffusion-confidence-threshold F` | 置信度阈值，越高揭示越保守 | **0.9** |
| `--diffusion-steps N` | **对 block_attention 路径无效**，别浪费时间调 | 忽略 |
| `--diffusion-n-seq N` | 并行序列数（prompt 复制 N 份） | 批量场景用 4 |

---

## 视觉链路

```
用户拖图进 Cherry
       │
       ▼
POST /v1/chat/completions  (messages 里带 image_url)
       │
       ▼
    模型有 mmproj？──是──► 直接传图给 llama-server（Qwen-VL 系）
       │
       否（盘古这类纯文本模型）
       ▼
   _ocr_messages_if_needed()
       │
       ▼
   llama-server + Xiaomi-OCR-0（8091 端口，按需拉起）
       │
       ▼
   把 image 块替换成「【图片内容（OCR 提取）】...」
       │
       ▼
   盘古基于文字回答
```

**OCR 不是模型**：不计入 `/v1/models`，Cherry 下拉框看不到，180 秒空闲后自动卸载。

实测（会议纪要截图，640×280）：

| 环节 | 耗时 |
|---|---|
| OCR 单次识别 | **0.7 秒**（服务已加载） |
| OCR 冷启动 | 1.8 秒 |
| 完整链路（图片 → 盘古回答，自回归） | 64.1 秒（含模型加载） |
| 完整链路（图片 → 盘古回答，扩散） | 43.8 秒 |

---

## 按需启动（推荐）

模型常驻吃 6.6 GB 显存，会和自回归的 9B 抢。用 `server/diffusion_daemon.py` 做一层极轻的守护：

- 守护器本身只占几 MB 内存，**不加载模型**
- Cherry 第一次请求时才拉起 `llama-diffusion-cli.exe`（内部用 8093）
- CLI 空闲 `DIFFUSION_IDLE_SECONDS` 秒（默认 180）自动退出，显存还给别人
- 工具调用 / OCR / 思考全在 CLI 里，守护器只做透明转发

```bash
# 守护器监听 8092，子进程跑在 8093
PANGU_UNLOAD_URL=http://127.0.0.1:8765/v1/unload DIFFUSION_IDLE_SECONDS=180 \
  python server/diffusion_daemon.py
```

Cherry 里仍然填 `http://127.0.0.1:8092/v1`，模型名 `pangu-diffusion-7b`。

实测：冷启动 6.0 秒拉起 + 31.8 秒生成 = 37.8 秒；热请求 31.5 秒；空闲后显存从 6.7 GB 回落到 1.3 GB。

---

## 完全独立运行

`llama-diffusion-cli.exe` 加了 `--diffusion-http` 之后，**自己就是完整的 OpenAI 兼容服务**，
不再需要任何 Python 代理进程：

| 能力 | 实现位置 | 说明 |
|---|---|---|
| 模型加载 / 块扩散推理 | C++（llama.cpp） | 同一份 GGUF |
| HTTP 接口 | C++（cpp-httplib） | `/health`、`/v1/models`、`/v1/chat/completions` |
| 工具调用 | C++（内建） | `read_file` / `write_file` / `list_dir`，最多 4 轮 |
| 图片 OCR | C++ 调外部 `llama-server:8091` | 没起就降级成「【图片（OCR 未启用）】」占位 |
| 空闲卸载 | C++ 线程 | 环境变量 `DIFFUSION_IDLE_SECONDS`，0=常驻 |

工具调用有三条关键经验（都是踩出来的）：

1. **必须给 few-shot 示例**。只写「输出 JSON」它会在「我该怎么用工具」上自我辩论几十轮，
   47 秒都不吐一个 JSON；给两个例子后 4.5 秒就吐出来了。
2. **第一轮给短预算（160 token）**。块扩散一次生成 32 token，预算一长它就一路思考下去；
   预算短反而逼它直接给调用。拿到工具结果后再放开预算写答案。
3. **工具结果要说成「文件内容」**。说「工具的返回值」它会把数据当成参数说明，
   回答「文件里没有端口号」；改成「文件 X 的完整内容是：」它才认得这是数据。

实测（Vulkan / Q4_K_M / 32K 上下文 / q8_0 KV）：

| 请求 | 耗时 | 结果 |
|---|---|---|
| 纯文本对话 | 21 s | 正常回答（含思考链） |
| `read_file` 读端口号 | 20 s | ✅ 正确答 8080 |
| `write_file` 写文件 | 30 s | ✅ 成功写入 |
| 图片 → OCR → 回答 | 52 s | ✅ 正确提取参会人/结论 |

显存占用：**6.9 GB / 8.15 GB**（32K 上下文 + q8_0 KV）。

---

## 已知限制：思考链关不掉，长 prompt 会退化

这一节把话说透，免得后来的人重复踩坑。**下面这两个问题我没能解决，需要社区帮忙**。

### 现象一：思考链关不掉

盘古 R-7B-Diffusion 的 `chat_template` 一共 706 字符，只有 5 个角色标记：

```
[unused9]系统：
[unused9]用户：
[unused9]助手：
[unused9]工具：
[unused9]方法：
```

**没有任何 `think` / `nothink` / `reasoning` 分支**。也就是说，OpenAI 协议里那个
`chat_template_kwargs: {"enable_thinking": false}` 对它完全无效——那个开关是靠模板里的
`{% if enable_thinking %}` 起作用的，它没有这个 if。

我试过四种办法，全部失败：

| 方法 | 结果 |
|---|---|
| 普通提问 | 228 字符，全是「用户让我…我需要…」 |
| system 提示「直接给答案，不要写思考过程」 | 251 字符，**还是思考**（而且幻觉自称「我是 DeepSeek」） |
| few-shot（先问 `1+1=?` 让它答 `2`，再问正题） | 218 字符，还是思考 |
| 预填 assistant 开头 ` ```c\n#include <stdio.h>\n ` | 211 字符，**退化成逗号复读** |

自回归路径（`llama-server` + 同一份 GGUF）也一样：给四道题的清晰原文、关了
`enable_thinking`、`max_tokens=2400`，跑 306 秒出 3504 字符，依然是「先长篇分析、再说要开始写」。
**这说明「先思考再答」是 SFT 训练灌进去的刚性行为，不是推理参数能关掉的。**

### 现象二：prompt 一长就退化复读

这是更致命的一个。盘古 Q4_K_M 在块扩散下的可用 prompt 长度大约在 **100 字**以内：

| prompt | 耗时 | 输出 | 结果 |
|---|---|---|---|
| `1+1=?只回答数字` | 3.9 s | 1288 字节正常回答 | ✅ |
| **纯文本技术规格（200 字，无图无歧义）** | **2.4 s** | **44 字符** `注意：阶乘函数fact，，` | ❌ 复读 |
| OCR 文本（658 字） | 40.3 s | 1038 字符分析题意 | ❌ |
| OCR 文本 + `max_tokens=8000` | 120.9 s | 5258 字符分析题意 | ❌ |

**注意第二行**：我特意给了完全清晰、无歧义的技术规格（「写 fact/mypow/isprime 三个函数，
第一行 #include，直接给代码」），**连图片都没给**，它还是 44 个字符就退化成复读。

这不是 prompt 工程能救的。原因是块扩散的解码方式：

- 自回归：一次 1 token，走偏了下一个 token 还能纠回来
- 块扩散：一次生成 32 token 的**整块**，一旦这块滑进复读，整块报废，后面每个块都跟着复读

Q4_K_M 量化又进一步放大了这个问题。官方 README 里 MMLU 81.66 的成绩是 **FP32 权重 +
他们自己的 PyTorch 实现（带 batching 和融合 SDPA kernel）** 跑出来的，llama.cpp 的
Q4_K_M 移植版拿不到这个质量。

### 我做的缓解措施（治标不治本）

| 措施 | 位置 | 效果 |
|---|---|---|
| 块间复读刹车：本块与上一块 ≥90% token 相同就停 | `diffusion.cpp` | 整句循环立刻断 |
| 块内复读刹车：块内某 4-gram 重复 ≥3 次就停 | `diffusion.cpp` | 重复句从数十降到 0 |
| `_cut_repeats`：同一短单元重复 ≥3 次压到 2 次 | `diffusion_daemon.py` | 一屏 `,,,,` 不再出现 |
| `_extract_code`：找到代码标记就裁掉前面的思考链 | `diffusion_daemon.py` | 有代码时只显示代码 |
| few-shot + 首轮 160 token 预算 | `diffusion-cli.cpp` | 工具调用从 47 s 不出降到 4.5 s |
| 参数调优 `small=8 th=0.9` | 启动参数 | 质量/速度最佳平衡点 |

**这些只能止损，不能让它产出正确代码。**

---

## 寻解决方案：欢迎来 PR

如果你能解决下面任意一个问题，这个项目的可用性会有质的提升。**欢迎提 Issue 或 PR。**

### 问题 1：怎么关掉盘古的思考链？

**目标**：让模型直接给答案，不输出「用户让我…我需要…」那一段。

**我试过没用的**：system prompt、few-shot、assistant 预填、`enable_thinking`、
`reasoning_effort`、OpenAI 的 `chat_template_kwargs`。

**可能的方向**：
- 改 GGUF 里的 chat template？—— 但模板里根本没有 think 分支，改成什么样才能压制住 SFT 行为？
- 用 logit bias 在开头压掉「用户」「我」「需要」这些 token？—— llama.cpp 的
  `--logit-bias` 支持逐个 token 加惩罚，但盘古的词表 153k，要查 token id
- 训练数据的 assistant 回复前有没有特殊标记（比如 `<thought>`）被模板吃掉了？
  查 `tokenizer_config.json` 的 `added_tokens_decoder` 可能能找到线索
- 直接微调：用「问题→代码」的纯数据做 LoRA，成本高但根治

### 问题 2：怎么让块扩散在长 prompt 下不退化成复读？

**目标**：200~1000 字的 prompt 也能正常生成代码。

**可能的方向**：
- **块大小动态调整**：prompt 越长，`block_length` 越小（32 → 16 → 8），
  降低单块走偏的影响面。我测过 16/8 但没系统对比
- **采样策略**：现在 `--temp 0` 是贪心，最容易复读。改成 `temp 0.3 + top_p 0.9`？
  需要系统跑一组对照
- **confidence threshold 调优**：现在是 0.9。降到 0.7 会揭更多 token，
  但可能停在半截；升到 0.95 更保守但更慢
- **换个量化档次**：Q6_K（6.14 GB）或 Q8_0（7.95 GB）质量应该更好，
  但 8 GB 卡放不下（Q6_K + 32K KV 刚好 7.24 GB，可以试）
- **官方实现对照**：用 `openpangu` 仓库的 `inference/generation_utils.py`
  跑一遍同样的 prompt，确认是「模型问题」还是「llama.cpp 移植问题」。
  这需要 30 GB FP32 权重 + PyTorch，我没跑

### 问题 3：识图链路（三道坎，我只解决了一道）

这一节是用户实际用下来最痛的地方。从「贴一张试卷截图让它写代码」到「拿到代码」，
中间有三道坎，我只通了第一道半。

#### 坎 1：Cherry 发请求时把图片丢了

**现象**：在 Cherry 里贴图提问，后端收到的是这样：

```
[daemon 16:22:28] 抓包 POST /v1/chat/completions：2 msgs, 无图
[daemon 16:22:28] 收到（39244 字节）      ← 39 KB，全是 system prompt 文本
```

`content` 只剩纯字符串，图彻底没了。

**但数据库里是有的**。翻 `cherrystudio.sqlite` 的 `agent_session_message.data`，那条消息存的是：

```json
{"type":"text","text":" C语言做前四题，只要代码不编译","providerMetadata":{...}},
{"type":"file","mediaType":"image/jpeg",
 "url":"file:///C:/Users/HP/AppData/Roaming/CherryStudio/Data/Files/01a2266b-8949-749c-b517-81d39c264094.jpg",
 "filename":"图片1.jpg"}
```

**存着 `type:"file"` + `file:///` 路径，但发给模型时被 Cherry 过滤了。**

**我做的兜底**：守护器发现请求里没图，就去 `cherrystudio.sqlite` 的
`agent_session_message_file_ref`（`role='attachment'`）关联 `file_entry` 表，
捞最近 15 分钟内上传的图片，自己转 base64 送 OCR。

```python
# diffusion_daemon.py，环境变量 CHERRY_DB_AGE 控制时间窗（默认 900 秒）
def _grab_from_cherry_db(age_sec):
    """Cherry 在 Agent 模式下发请求时会把附件丢掉，只能从它的库里兜底捞。"""
```

**代价**：这个兜底很脏——时间窗内的**任意**图片都会被当成这次的附件。
如果你 15 分钟内发过别的图，可能捞错。

**没解决的部分**：为什么 Cherry 要丢图？是不是模型能力声明缺了什么字段、
或者 Agent 模式有独立开关？我查了 `user_model` 表，`input_modalities` 已经是
`["text","image"]`、`input_modalities_explicit=1`、`capabilities` 含 `vision`，
跟官方 vision 模型的配置一致，但它就是不发。

#### 坎 2：OCR 认不准公式

**现象**：`Xiaomi-OCR-0` 对试卷里的数学公式识别率很低，实测对照：

| 试卷原文 | OCR 输出 |
|---|---|
| `mpow()` | `mmow()` |
| `x²/3 + x²/2 + x/(n+1)²` | `x²/3 + x²/2 + x²/(n+1)` |
| `1+2*3+3+...+k` | `11+2*3+3+...+k` |
| `isprime` | `irprime` |

公式符号（上标、分式、求和号）几乎全错。识别出的文字段落本身是对的，
一碰到公式就崩。

**测过的**：`Xiaomi-OCR-0.Q4_K_M`（504 MB）+ `mmproj-bf16`（197 MB）。
换 `Q6_K`（600 MB）应该会好一点，但我没系统对比过。

#### 坎 3：模型看到矛盾就开始辩论

**这是最致命的一道。** OCR 把公式认错之后，送进模型是这样：

```
任务 3. ……求式 x²/3 + x²/2 + x²/(n+1) 的值
```

模型一读，发现「刚才说要算 x 的幂次，但式子里的 x 没有指数变量」→ 开始分析：

> 注意：题目中表达式表达式混乱，但根据上下文，应该是计算 s = x/11 + x²/2 + x + ... 
> 但题目中写的是：s = x/11 + x²/2 + x²/2 + 3 +... 这里可能是笔误，但根据题目描述，
> 应该是计算一个表达式，其中表达式包括：x/11, x²/2, x²/2（重复？），然后一系列 3……

然后就卡在这里，**5258 个字符全是辩论，0 个 `#include`**。

用户截图里那种「但k的值未给出，可能需要用户输入」反复几十遍，来源就是这里。

**我试过没用的**：

| 试的 | 结果 |
|---|---|
| prompt 里写「公式可能有识别误差，忽略这些误差」 | **更糟**——它抓着这句分析识别误差 |
| prompt 里写「不要评论识别是否正确，不要讨论题目」 | 还是讨论 |
| system prompt「你是代码生成器，第一行必须 #include」 | 1038 字符，0 个 #include |
| 换成完全清晰无歧义的技术规格（连图都不给） | **44 字符就退化成复读** |

**根本原因**：盘古是「慢思考」SFT 模型，训练数据里遇到含糊题意就是要反复确认。
你没法用 prompt 把这种条件反射盖掉。

#### 这三道坎叠起来的后果

```
你贴图 → Cherry 丢图 → 守护器从数据库捞 → OCR 认错公式 → 模型辩论 → 不给代码
```

**每一环都降一点成功率，四环叠起来就基本不可用。**

**对比：同样一张图给 `Qwen3.5-9B`（自带视觉，不走 OCR）**：

```c
int isprime(int n) {
    if (n <= 1) return 0;
    for (int i = 2; i * i <= n; i++)
        if (n % i == 0) return 0;
    return 1;
}
```

`mypow`/`fact`/`isprime` 全对，`#include` 齐全，直接给代码，一句废话没有。

#### 可能的方向（欢迎 PR）

| 坎 | 想法 |
|---|---|
| 1 | 查 Cherry 源码里「什么时候把 `type:"file"` 转成 `image_url`」，找出触发条件；或者给 Cherry 提 Issue |
| 2 | 换公式 OCR：`pix2tex`（LaTeX-OCR）、`Nougat`、`SAM-OCR`；或用 Qwen2.5-VL 直接出 LaTeX；或两段式（OCR 出粗稿 → 视觉模型校对公式部分） |
| 3 | 换掉盘古（见问题 4）；或者用「先把 OCR 文本转成一句技术规格再喂给模型」的两段式架构 |
| 全部 | **直接上视觉模型**——`Qwen3.5-9B` 有配套 `mmproj-qwen3.5-9b-unc.gguf`（0.86 GB），llama-server 挂上一句话就能传图，不需要 OCR 这一层。这条路的代价只是显存（9B Q4 5.24 GB + mmproj 0.86 GB ≈ 6.1 GB，8 GB 卡放得下） |

### 问题 4：有没有更好的小模型替代盘古？

**要求**：7B 级、量化后 ≤5 GB、能在 8 GB 显存跑、支持 function calling。

盘古的优势是「块扩散快」，但实测 Vulkan 上扩散 11.3 s / 128 token vs 自回归 2.6 s，
**扩散在 llama.cpp 里反而更慢**（详见上文「4.3 倍」的分析）。

如果有个同量级、自回归、质量稳的小模型，盘古的扩散优势就没什么意义了。
已知可选：`Qwen3.5-9B`（5.24 GB，自带视觉 mmproj）、`GLM-4-9B`、`MiniCPM-4-8B`。


---

## 适用场景建议

基于上面的限制，实际使用时这样分工：

| 任务 | 推荐 | 原因 |
|---|---|---|
| **图片 + 代码** | `Qwen3.5-9B`（自带视觉） | 实测同图直接出完整可编译 C 代码，一句废话没有 |
| **短问答（<100 字）** | 盘古扩散 | 18~30 秒，质量好 |
| **读文件 / 写文件 / 列目录** | 盘古扩散（带 tools） | 20~30 秒，few-shot 修好后能稳定调用 |
| **长文本生成 / 复杂推理** | 不用盘古 | 会退化复读或陷入题意分析 |
| 长时间对话 | 不用盘古 | 上下文一长就触发上面的问题 |

**一句话**：盘古扩散适合「短、明确、单步」的任务；一旦要求它
「先理解清楚再动手」，它就会卡在理解那一步。

## 目录结构

```
PanguDual-miOCRvision-llama/
├── README.md                          本文件
├── docs/
│   ├── 01-architecture.md             双解码原理 + 为什么扩散慢
│   ├── 02-build.md                    编译指南（CUDA 失败 → Vulkan 的坑）
│   ├── 03-vision.md                   OCR 链路实现细节
│   ├── 04-integration.md              接入 Cherry Studio
│   └── 05-cuda.md                     CUDA 可行性（未测试）
├── patch/
│   ├── pangu-diffusion-llamacpp.patch 上游补丁（HelloSun，基于 b11719）
│   ├── upstream-diffusion.cpp         打过补丁的 diffusion.cpp（参考）
│   ├── upstream-diffusion.h           打过补丁的 diffusion.h（参考）
│   └── local-diffusion-cli.cpp        本地改动：--diffusion-http + 工具/OCR/空闲卸载
├── scripts/
│   ├── build_vulkan.ps1               Vulkan 编译（推荐，无需 VS2022）
│   ├── build_cuda.ps1                 CUDA 编译（⚠️ 未测试，详见 docs/05-cuda.md）
│   ├── build_cpu.ps1                  CPU 编译（10 分钟出结果）
│   ├── install_cuda_slim.py           精简 CUDA 13 安装（只下 5 个组件）
│   ├── install_vulkan.ps1             Vulkan SDK 静默安装
│   ├── fetch_source.py                从 jsDelivr 拉 llama.cpp 源码（国内唯一可用通道）
│   ├── apply_patch.py                 打盘古扩散补丁
│   └── download_models.py             ModelScope 高速下载（23 MB/s）
├── server/
│   ├── pangu_vision.py                OCR + 自回归路由（8765，独立可跑）
│   └── diffusion_proxy.py             ⚠️ 已废弃：扩散现在由 exe 自己做 HTTP
└── config/
    └── cherry-provider.md             Cherry Studio 配置步骤
```

---

## 快速开始

### 0. 环境要求

- Windows 10/11 x64
- 可用显存 ≥ 7 GB（7B Q4_K_M + 8K KV 约 6.2 GB）
- MSVC 2019/2022（VS 2026 能编 CPU/Vulkan，但 CUDA 会崩，见 [docs/05-cuda.md](docs/05-cuda.md)）
- CMake 3.20+、Ninja
- Python 3.10+（只用于下载和跑代理，不装 torch）

### 1. 下模型

```bash
python scripts/download_models.py
```

会下三个文件到 `models/gguf/`：

| 文件 | 大小 | 用途 |
|---|---|---|
| `pangu-diffusion-q4km.gguf` | 4.59 GB | 主模型（自回归 + 扩散共用） |
| `Xiaomi-OCR-0.Q4_K_M.gguf` | 504.8 MB | OCR 主模型 |
| `Xiaomi-OCR-0.mmproj-bf16.gguf` | 197.7 MB | OCR 视觉编码器 |

走 ModelScope（23 MB/s），不走 hf-mirror（0.16 MB/s，会限速）。

### 2. 编 llama.cpp

**推荐 Vulkan 后端**（已实测）：

```powershell
.\scripts\build_vulkan.ps1
```

约 8 分钟，产出 `build-vulkan\bin\llama-diffusion-cli.exe` 和 `llama-server.exe`。

**CUDA 后端**（⚠️ 本仓库的 CUDA 方案未测试）：

```powershell
.\scripts\build_cuda.ps1 -Source D:\src\llama.cpp -Out D:\build-cuda `
                         -CudaRoot D:\localAI\runtime\cuda13
```

脚本会先做版本体检：MSVC 14.5x 直接劝退（CUDA 13.0.48 的 `cudafe++` 只认 14.4x，遇到 14.5x 会 `0xC0000005 ACCESS_VIOLATION`）。如果你的环境是 VS 2022，可以试；预期比 Vulkan 快 20~30%。完整分析见 [docs/05-cuda.md](docs/05-cuda.md)。

**为什么默认 Vulkan**：本机是 VS 18（MSVC 14.51），CUDA 编译跑不通；Vulkan 拿到约 70~80% 性能，零额外依赖，289 MB 装完就能用。

### 3. 起服务

**扩散：一个 exe 就够，不需要任何 Python**

```powershell
.\scripts\run_diffusion.ps1                 # 默认 8092 端口，常驻
.\scripts\run_diffusion.ps1 -IdleSeconds 300   # 空闲 5 分钟自动退出
```

或者手动：

```powershell
.\build-vulkan\bin\llama-diffusion-cli.exe `
    -m .\models\gguf\pangu-diffusion-Q4_K_M.gguf `
    -c 32768 -p x `
    --diffusion-block-length 32 --diffusion-small-block 8 `
    --diffusion-confidence-threshold 0.9 `
    -ngl 99 --temp 0 -ctk q8_0 -ctv q8_0 `
    --diffusion-http 8092
```

**自回归 + OCR**（可选，想用 llama-server 那套时）：

```bash
python server\pangu_vision.py --serve
```

### 4. 接 Cherry

见 [config/cherry-provider.md](config/cherry-provider.md)。

扩散填 `http://127.0.0.1:8092/v1`，模型名 `pangu-diffusion-7b`，能力开 `function_calling` + `vision`。
自回归填 `http://127.0.0.1:8765/v1`，模型名 `pangu-diffusion-q4km`。

---

## 致谢

- [openPangu-R-7B-Diffusion](https://huggingface.co/openpangu/openPangu-R-7B-Diffusion) —— 华为盘古扩散语言模型
- [HelloSun/openPangu-R-7B-Diffusion-Q4KM](https://huggingface.co/HelloSun/openPangu-R-7B-Diffusion-Q4KM) —— GGUF 量化 + llama.cpp 补丁
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) —— 推理引擎（本仓库基于 b11719）
- [prithivMLmods/Xiaomi-OCR-0-GGUF](https://huggingface.co/prithivMLmods/Xiaomi-OCR-0-GGUF) —— OCR 模型

---

## 生态

- **[ZhouRuler](https://github.com/AstraZhou21/ZhouRuler)** ——
  零依赖规则引擎，挡在模型前面处理算术 / 日期 / 单位 / 进制 / 读文件 / 列目录，
  **0.02 秒返回且不幻觉**。Python + C++ 双版本。

  **为什么和本项目配套**：盘古的 chat template 只有 5 个角色标记，
  **没有 think / nothink 开关**，思考链关不掉（本项目 README 里「已知限制」那节有完整对照实验）。
  规则层把能 100% 确定的任务先接住——
  「1+1=?」从 160 秒变 0.02 秒，「今天几号」从 90 秒超时变即答——
  剩下的才交给模型，模型的毛病就少了一大半。

  接入方式：把原本指向 `:8092` 的客户端改成指向 ZhouRuler 的 `:8090`，
  ZhouRuler 再用 `--backend http://127.0.0.1:8092/v1` 转发给这里的扩散服务。

## 许可

MIT License © 2026 Astra Zhou

---

**关键词**：盘古 / Pangu / openPangu / PanguEmbedded / 块扩散 / block diffusion / dLLM /
扩散语言模型 / diffusion language model / llama.cpp / GGUF / Vulkan / CUDA / Windows 编译 /
OCR / Xiaomi-OCR / 视觉预处理 / vision preprocessing / 多模态 / multimodal /
OpenAI 兼容 / OpenAI-compatible / Cherry Studio / 本地大模型 / local LLM /
离线推理 / offline inference / 昇腾 / Ascend / 小模型 / small language model
