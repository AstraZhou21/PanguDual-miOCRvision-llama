# 04 · 接入：Cherry Studio

## 端口约定

| 端口 | 服务 | 用途 |
|---|---|---|
| **8765** | 自回归路由（`pangu_vision.py --serve`） | OpenAI 兼容，支持图片 OCR、工具循环、多模型切换 |
| **8092** | 扩散服务（`llama-diffusion-cli --diffusion-http`） | OpenAI 兼容，**内置于 C++，无 Python 依赖** |
| **8091** | OCR 服务（内部，按需拉起） | 不给客户端用 |
| 8080 | Strata（可选，125B） | 另一套引擎，与本项目无关 |
| 11434 | Ollama（可选） | 与本项目无关 |

---

## Cherry Studio

### 1. 加 provider

设置 → 模型服务 → 添加 → **OpenAI**

| 字段 | 填什么 |
|---|---|
| 名称 | `盘古本地` |
| API 地址 | `http://127.0.0.1:8765/v1` |
| API 密钥 | 随便填（本地不校验），比如 `sk-local` |

再加一个：

| 字段 | 填什么 |
|---|---|
| 名称 | `盘古扩散` |
| API 地址 | `http://127.0.0.1:8092/v1` |
| API 密钥 | `sk-local` |

### 2. 加模型

Cherry 会自动拉 `/v1/models` 列表。如果没自动出现，手动加：

| provider | 模型 ID | 显示名 | 上下文 |
|---|---|---|---|
| 盘古本地 | `pangu-diffusion-q4km` | 盘古 7B 自回归 | 32768 |
| 盘古扩散 | `pangu-diffusion-7b` | 盘古扩散 7B | **32768** |

### 3. 开功能调用（可选）

模型设置里，`能力` 勾上 **函数调用**。这样 Cherry 的 MCP 工具能用。

盘古的 chat template 没有 `tools` 槽位，所以工具循环在**服务端**做：

```
Cherry 发 tools → 8765 解析 → 注入 prompt → 盘古输出 JSON
→ 8765 执行工具 → 结果塞回 prompt → 盘古答 → 只把答案回给 Cherry
```

Cherry 看到的是一次普通对话。

### 4. 开视觉（可选）

模型设置里勾 **视觉**。然后直接拖图进聊天框。

**注意**：Cherry 有个坑——如果模型的 `capabilities` 只写 `function_calling` 不写 `vision`，它会把图片降级成文件路径传给模型（模型收到的是字符串路径，不是图片数据）。

必须两个都写：

```json
{
  "capabilities": ["function_calling", "vision"],
  "input_modalities": ["text", "image"],
  "input_modalities_explicit": 1
}
```

### 5. 直接改 sqlite（高级）

Cherry 的配置在：

```
C:\Users\<用户>\AppData\Roaming\CherryStudio\Data\cherrystudio.sqlite
```

关键表：

**`user_provider`**

```sql
insert or replace into user_provider
  (provider_id, preset_provider_id, name, endpoint_configs,
   default_chat_endpoint, api_keys, auth_config, is_enabled, order_key)
values
  ('pangu-diffusion', 'openai', '盘古扩散',
   '[{"type":"openai","baseUrl":"http://127.0.0.1:8092/v1"}]',
   'openai-chat-completions', '[]', '{}', 1, 0);
```

**`user_model`**

主键 `id` 必须是 `provider_id::model_id` 复合串：

```sql
insert or replace into user_model
  (id, provider_id, model_id, name, description, capabilities,
   input_modalities, output_modalities, endpoint_types,
   context_window, max_output_tokens, supports_streaming, parameters)
values
  ('pangu-diffusion::pangu-diffusion-7b', 'pangu-diffusion',
   'pangu-diffusion-7b', '盘古扩散 7B', '块扩散解码',
   '["function_calling"]', '["text"]', '["text"]',
   '["openai-chat-completions"]', 32768, 8192, 1,
   '{"max_tokens":8192,"temperature":0}');
```

> **`max_tokens` 必须设 8192**。盘古没有 nothink 开关，回答前会先输出思考链；用 512 时预算常被思考吃光，正式答案被截断。详见 [cherry-provider.md](../config/cherry-provider.md#关于-max_tokens)。

**改库顺序**（必须）：

```
1. 提权杀 Cherry
2. 改 sqlite
3. 提权重启 Cherry
```

不按顺序，Cherry 退出时会把内存里的旧配置写回去，覆盖你的修改。

```powershell
Start-Process taskkill.exe -ArgumentList '/F /IM "Cherry Studio.exe"' -Verb RunAs -Wait
# ... 改库 ...
Start-Process -FilePath "C:\Users\<用户>\AppData\Local\Programs\Cherry Studio\Cherry Studio.exe" -Verb RunAs
```

**Cherry 必须以管理员运行**，否则它启动后立即退出（退出码 0、无日志、无 userData）。

---

## curl 测试

### 纯文本

```bash
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "pangu-diffusion-q4km",
    "messages": [{"role":"user","content":"1+1等于几？只回答数字"}],
    "max_tokens": 64,
    "temperature": 0
  }'
```

### 图片（自动 OCR）

```python
import base64, json, urllib.request

raw = open("screenshot.png", "rb").read()
b64 = "data:image/png;base64," + base64.b64encode(raw).decode()

body = {
    "model": "pangu-diffusion-q4km",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": b64}},
            {"type": "text", "text": "这张图里写了什么？"}
        ]
    }],
    "max_tokens": 512,
    "stream": False
}
req = urllib.request.Request(
    "http://127.0.0.1:8765/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"})
print(json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["message"]["content"])
```

### 流式

```bash
curl -N http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"pangu-diffusion-q4km","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

### 工具调用

```json
{
  "model": "pangu-diffusion-q4km",
  "messages": [{"role":"user","content":"读一下 D:\\work\\config.txt，告诉我端口"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "read_file",
      "description": "读取文件内容",
      "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"]
      }
    }
  }]
}
```

---

## 服务常驻（Windows 计划任务）

`pythonw.exe` 是提权进程，普通 `Stop-Process` 杀不掉，而且直接前台启动会被父进程回收。用计划任务：

```powershell
schtasks /Create /TN "PanguDual" /TR "<项目>\runtime\python\pythonw.exe <项目>\server\pangu_vision.py --serve" /SC ONLOGON /RL HIGHEST /F
schtasks /Run /TN "PanguDual"
```

**改完代码必须重启**：

```powershell
# pythonw 是提权进程，普通 Stop-Process 杀不掉
Start-Process taskkill.exe -ArgumentList "/F /PID <pid>" -Verb RunAs -Wait -WindowStyle Hidden
& schtasks /Run /TN "PanguDual"
```

---

### 上下文与显存

扩散版的上下文由 `-c` 决定，它同时也是「prompt + 生成」的总上限：

```powershell
-c 32768 `
-ctk q8_0 -ctv q8_0 `
-ub 512
```

| 参数 | 说明 |
|---|---|
| `-c 32768` | 上下文 32768 token（模型原生上限，q8_0 KV 实测占 6.8 GB） |
| `-ctk/-ctv q8_0` | KV cache 量化，32K 的 KV 从 14 GB 降到 6.8 GB |
| `-ub 512` | batch 大小，与生成长度无关 |

实测显存峰值 **6.8 GB / 8.2 GB**。

> 如果显存更紧张，把 `-c` 降到 16384、`-ctv` 用 `q4_0`，还能再省 1.5 GB。

## 故障排查

| 现象 | 检查 |
|---|---|
| 503 加载超时 | 显存被别的模型占了？`nvidia-smi` 看占用 |
| 首字为空、`finish=length` | 思考链吃光 token，加 `chat_template_kwargs={"enable_thinking":false}` |
| SSE 卡住不结束 | 响应头缺 `Connection: close`，服务端要 `self.close_connection = True` |
| 图片被当文件路径 | Cherry 的 `capabilities` 缺 `vision` |
| 模型下拉框没有 | `/v1/models` 返回了吗？Cherry 要重启才重新拉 |
| 改了代码没生效 | 进程没重启（见上面） |
| 扩散返回空 | prompt 长度 ≥ `max_length`（`-ub` 值），调大 `-ub` |

---

## 性能参考

| 场景 | 首字延迟 | 速度 |
|---|---|---|
| 自回归，模型已热 | 0.3 秒 | 50 tok/s |
| 自回归，冷启动 | 10 秒 | 50 tok/s |
| 扩散，模型已热 | 3 秒 | 11 tok/s |
| 扩散，冷启动 | 24 秒 | 11 tok/s |
| OCR 单张图 | 0.7 秒 | —— |

## 两个引擎互斥（显存装不下两个模型时）

自回归 9B（约 5.2 GB）+ 扩散 7B（32K 上下文约 6.8 GB）= 12 GB，8 GB 显存装不下，必须让它们轮流上场。

**两个服务都暴露了 `GET /v1/unload`**：

| 服务 | 端点 | 效果 |
|---|---|---|
| 自回归 8765 | `GET /v1/unload` | 立刻 terminate `llama-server`，返回 `{"ok":true,"unloaded":"模型名"}` |
| 扩散 8090 | `GET /v1/unload` | 停掉 `llama-diffusion-cli` 子进程，返回 `{"ok":true,"unloaded":true/false}` |

**自动互斥**（两个方向都做了）：

- 扩散代理启动子进程前会调 `PANGU_UNLOAD_URL`（默认空串 = 不互斥；设为 `http://127.0.0.1:8765/v1/unload` 即启用）。
- 自回归 `llama_start()` 里会调 `DIFFUSION_UNLOAD_URL`（默认 `http://127.0.0.1:8090/v1/unload`，设为空串关闭）。

**实测（8 GB 卡）**：

| 顺序 | 显存变化 |
|---|---|
| 先加载 9B | 7628 MiB |
| 请求扩散 | 自动卸载 9B → 扩散占 6663 MiB |
| 先跑扩散 | 6665 MiB |
| 请求 9B | 扩散被停 → 9B 占 7703 MiB |

日志里能看到：
```
[diffusion-proxy] 已让自回归卸载: {"ok": true, "unloaded": "qwen3.5-9b-uncensored"}
[diffusion-proxy] 已停止（外部引擎请求卸载）
```
