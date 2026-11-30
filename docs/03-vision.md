# 03 · 视觉：OCR 作为预处理步骤

## 为什么不是"视觉模型"

盘古的 `config.json` 里没有 `vision_config`：

```json
{
  "architectures": ["PanguEmbeddedForCausalLM"],
  "model_type": "PanguEmbedded",
  "num_hidden_layers": 34,
  "hidden_size": 12800,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "max_position_embeddings": 32768,
  "vocab_size": 153000,
  "tie_word_embeddings": false
}
```

GGUF 目录里也没有配套 mmproj。**它是纯文本模型。**

所以视觉只能从外面补。两条路：

| 方案 | 代价 | 能做什么 |
|---|---|---|
| 给盘古训练视觉编码器 | 不可能（要重训） | —— |
| **外面挂 OCR，图片→文字** | 700 MB + 0.7 秒 | 读文字、表格、代码、报错 |

本仓库选后者。

**OCR 的边界**（README 里也写了）：
- ✅ 能读：截图文字、表格数据、代码、报错信息、文档内容
- ❌ 不能：物体识别、颜色、表情、手写体（准确率下降）

对"看这张截图报了什么错"这类需求，OCR 比视觉编码器**更准**——不受视觉 token 分辨率限制。

---

## 设计原则：OCR 不是模型

三条硬要求：

1. **不出现在 `/v1/models`** —— Cherry 下拉框里看不到 `Xiaomi-OCR-0`
2. **只有纯文本模型才触发** —— 有 mmproj 的模型（Qwen-VL 系）直接传图，不走 OCR
3. **空闲自动卸载** —— 180 秒没调用就停进程，释放 700 MB 显存

---

## 完整流程

```
POST /v1/chat/completions
{
  "model": "pangu-diffusion-q4km",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
      {"type": "text", "text": "这张图里写了什么？"}
    ]
  }]
}
       │
       ▼
┌──────────────────────────────────────┐
│ _ocr_messages_if_needed(model, msgs) │
│                                      │
│  ① _payload_images(msgs)             │
│     提取所有 image_url               │
│                                      │
│  ② _model_has_vision(model)          │
│     查 MODEL_MMPROJ 映射表           │
│     ├ True  → 原样返回（直传图）     │
│     └ False → 继续 ③                 │
│                                      │
│  ③ _ocr_available()                  │
│     Xiaomi-OCR-0 两个文件在不在      │
│     └ 不在 → 塞占位文字（不崩）      │
│                                      │
│  ④ 逐张 _ocr_image(b64)              │
│     ├ _ocr_start()  按需拉起 8091    │
│     └ POST /v1/chat/completions      │
│                                      │
│  ⑤ _replace_images_with_text()       │
│     把 image 块换成「【图片内容（OCR 提取）】...」│
└──────────────────────────────────────┘
       │
       ▼
  转发给 llama-server（盘古）
       │
       ▼
  盘古基于文字回答
```

---

## 关键代码

### 判断模型有没有视觉

```python
MODEL_MMPROJ = {
    "qwen3.5-9b-uncensored.gguf": "mmproj-qwen3.5-9b-unc.gguf",
    # ... 有视觉能力的模型写这里
}

def _mmproj_for(path):
    """主模型对应哪个视觉编码器；没有就返回 None（纯文本模型）。"""
    mp = MODEL_MMPROJ.get(os.path.basename(path))
    if mp:
        full = os.path.join(GGUF_DIR, mp)
        if os.path.isfile(full):
            return full
    return None

def _model_has_vision(model):
    path = _gguf_path(model)
    return bool(path and _mmproj_for(path))
```

### 提取图片

```python
def _payload_images(messages):
    """从 OpenAI messages 里提取所有图片 URL（data: 或 http）。"""
    out = []
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    u = ((part.get("image_url") or {}).get("url") or "").strip()
                    if u:
                        out.append(u)
    return out
```

### 替换成文字

```python
def _replace_images_with_text(messages, texts):
    """把 messages 里的 image 块换成 OCR 出来的文字，其余不动。"""
    idx = 0
    out = []
    for m in messages or []:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    t = texts[idx] if idx < len(texts) else ""
                    idx += 1
                    parts.append({"type": "text",
                                  "text": "【图片内容（OCR 提取）】\n" + (t or "（没识别出文字）")})
                else:
                    parts.append(part)
            nm = dict(m)
            nm["content"] = parts
            out.append(nm)
        else:
            out.append(m)
    return out
```

### 按需拉起 OCR 服务

```python
OCR_FILE = "Xiaomi-OCR-0.Q4_K_M.gguf"
OCR_MMPROJ_FILE = "Xiaomi-OCR-0.mmproj-bf16.gguf"
OCR_PORT = int(os.environ.get("OCR_PORT", "8091"))
OCR_IDLE = int(os.environ.get("OCR_IDLE_SECONDS", "180"))

def _ocr_start(timeout=180):
    with _OCR_LOCK:
        if _ocr_ready():
            _OCR["last"] = time.time()
            return
        if not _ocr_available():
            raise RuntimeError("OCR 模型没下载")
        _ocr_stop()
        args = [LLAMA_EXE,
                "-m", os.path.join(GGUF_DIR, OCR_FILE),
                "--mmproj", os.path.join(GGUF_DIR, OCR_MMPROJ_FILE),
                "-c", "8192",
                "-ngl", "99",
                "--parallel", "1",
                "--host", "127.0.0.1", "--port", str(OCR_PORT),
                "--no-webui", "--jinja"]
        t0 = time.time()
        proc, log_path = _spawn_llama(args, "ocr-server.log")
        _OCR["proc"] = proc
        while time.time() - t0 < timeout:
            if proc.poll() is not None:
                _OCR["proc"] = None
                raise RuntimeError("OCR 服务启动失败")
            if _ocr_ready():
                _OCR["last"] = time.time()
                sys.stderr.write("[ocr] 已加载，用时 %.1fs\n" % (time.time() - t0))
                return
            time.sleep(0.4)
        _ocr_stop()
        raise RuntimeError("OCR 服务加载超时")
```

**注意**：`--parallel 1` 必须加。默认 4 个槽位会把 KV cache 放大 4 倍，显存紧张的卡放不下。

### 调用 OCR

```python
def _ocr_image(b64, prompt_text="请把这张图片里的所有文字完整提取出来，保持原有顺序和换行，不要添加任何解释。"):
    _ocr_start()
    url = b64 if b64.startswith("data:") else ("data:image/jpeg;base64," + b64)
    body = json.dumps({
        "model": OCR_FILE[:-5],
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": prompt_text},
        ]}],
        "max_tokens": 2048,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % OCR_PORT,
                                 data=body, headers={"Content-Type": "application/json"})
    _OCR["busy"] = int(_OCR.get("busy") or 0) + 1
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read().decode("utf-8"))
        return ((d.get("choices") or [{}])[0].get("message", {}) or {}).get("content", "") or ""
    finally:
        _OCR["busy"] = max(0, int(_OCR.get("busy") or 0) - 1)
        _OCR["last"] = time.time()
```

### 空闲看门狗

```python
def _ocr_watchdog():
    while True:
        time.sleep(15)
        try:
            if (_OCR.get("proc") and not _OCR.get("busy")
                    and time.time() - float(_OCR.get("last") or 0) > OCR_IDLE
                    and not _LLM.get("busy")):     # 主模型也空闲才停，避免抢显存
                _ocr_stop("%d 秒没调用" % OCR_IDLE)
        except Exception:
            pass

threading.Thread(target=_ocr_watchdog, daemon=True).start()
```

### 在路由里挂钩

```python
# /v1/chat/completions 的 do_POST 里，is_strata 判断之后
try:
    if not is_strata:
        _new_msgs, _ocr_used, _ocr_why = _ocr_messages_if_needed(
            model, payload.get("messages") or [])
        if _ocr_used:
            payload["messages"] = _new_msgs
            sys.stderr.write("[v1-ocr] %s\n" % _ocr_why)
except Exception as e:
    sys.stderr.write("[v1-ocr] 预处理失败（继续按原样转发）：%s\n" % e)
```

---

## 实测效果

测试图（640×280，用 System.Drawing 生成）：

```
会议纪要
日期：2026-11-29
参会人：张三、李四、王五
结论：下周三上线新版本
负责人：李四  电话 13800138000
```

**OCR 单次识别（服务已加载）：0.7 秒**

```
会议纪要
日期：2026-11-29
参会人：张三、李四、王五
结论：下周三上线新版本
负责人：李四 电话 13800138000
```

**全部正确，逐行保留。**

完整链路日志：

```
[ocr] 已加载，用时 1.8s
[v1-ocr] OCR 转文字
[v1] model=pangu-diffusion-q4km stream=False max_tokens=512 msgs=1 tools=0
[llama] 已加载 pangu-diffusion-q4km，用时 10.3s
```

| 链路 | 耗时 | 质量 |
|---|---|---|
| 自回归 + OCR（含首次加载） | 64.1 秒 | ✅ 要点全对 |
| 扩散 + OCR | 43.8 秒 | ✅ 要点全对 |

第二次请求（模型已热）大约 8~12 秒。

---

## 为什么 OCR 快

| 因素 | 说明 |
|---|---|
| 主模型小 | Q4_K_M 504.8 MB，比盘古（4.59 GB）小 9 倍 |
| 上下文固定 | `-c 8192`，不随对话增长 |
| 单轮无状态 | 每次都是独立 OCR，不累积历史 |
| 视觉编码器上 GPU | `-ngl 99` 把整个模型 + mmproj 都放显存 |

显存占用：OCR 约 1.2 GB，盘古约 6.2 GB，**两个同时常驻共 7.4 GB < 8.15 GB**，能共存。

---

## 想换别的 OCR 模型

改三个常量即可：

```python
OCR_FILE = "Xiaomi-OCR-0.Q4_K_M.gguf"
OCR_MMPROJ_FILE = "Xiaomi-OCR-0.mmproj-bf16.gguf"
OCR_PORT = 8091
```

任何 **llama.cpp 支持 + 有 mmproj** 的视觉模型都能换：

| 模型 | 大小 | 特点 |
|---|---|---|
| Xiaomi-OCR-0 Q4_K_M | 504.8 MB | 中文 OCR 强，表格/文档好 |
| Qwen2.5-VL-3B | ~2.5 GB | 通用视觉理解 |
| MiniCPM-V-2.6 | ~5 GB | 通用 + OCR |

换通用视觉模型后，`prompt_text` 也要改（不再是"提取文字"，而是"描述这张图"）。

---

下一篇：[04-integration.md](04-integration.md) —— 接入 Cherry Studio。
