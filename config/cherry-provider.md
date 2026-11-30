# Cherry Studio 配置

## 一、两个 provider

Cherry Studio → 设置 → 模型服务 → 添加 → **OpenAI**

### provider 1：盘古本地（自回归，快）

| 字段 | 值 |
|---|---|
| 名称 | `盘古本地` |
| API 地址 | `http://127.0.0.1:8765/v1` |
| API 密钥 | `sk-local`（本地不校验） |

模型：`pangu-diffusion-q4km`，上下文 `32768`

### provider 2：盘古扩散（慢，实验）

| 字段 | 值 |
|---|---|
| 名称 | `盘古扩散` |
| API 地址 | `http://127.0.0.1:8092/v1` |
| API 密钥 | `sk-local` |

模型：`pangu-diffusion-7b`，上下文 `32768`

---

## 二、能力开关（关键）

模型 → 编辑：

```
能力      : ☑ 函数调用   ☑ 视觉
输入模态  : 文本 + 图片
```

**必须两个都勾。**

Cherry 有个坑：如果 `capabilities` 里只写 `function_calling` 不写 `vision`，它会把图片**降级成文件路径字符串**传给模型。模型收到的是 `"C:\Users\...\image.png"` 这样的文本，不是图片数据。

只有 `input_modalities` 包含 `"image"` + `input_modalities_explicit=1`，Cherry 才会真的把图片 base64 发过来。

---

## 三、改 sqlite（脚本化配置）

Cherry 的库：

```
C:\Users\<用户>\AppData\Roaming\CherryStudio\Data\cherrystudio.sqlite
```

### 硬约束

| 约束 | 说明 |
|---|---|
| `user_model.id` | 必须是 `provider_id::model_id` 复合串 |
| `mcp_server.install_source` | 只接受 `builtin` / `manual` / `ai_assisted` / `protocol` / `unknown` |
| `agent.disabled_tools` | NOT NULL |
| Cherry 必须管理员运行 | 否则启动即退（退出码 0、无日志） |

### 顺序（不能错）

```
1. 提权杀 Cherry
2. 改 sqlite
3. 提权重启 Cherry
```

不按顺序：Cherry 退出时会把内存里的旧配置写回去，覆盖你的修改。

```powershell
Start-Process taskkill.exe -ArgumentList '/F /IM "Cherry Studio.exe"' -Verb RunAs -Wait
# ... 改库 ...
Start-Process -FilePath "C:\Users\<用户>\AppData\Local\Programs\Cherry Studio\Cherry Studio.exe" -Verb RunAs
```

### SQL

```sql
-- provider
insert or replace into user_provider
  (provider_id, preset_provider_id, name, endpoint_configs,
   default_chat_endpoint, api_keys, auth_config, is_enabled, order_key)
values
  ('pangu-diffusion', 'openai', '盘古扩散',
   '[{"type":"openai","baseUrl":"http://127.0.0.1:8092/v1"}]',
   'openai-chat-completions', '[]', '{}', 1, 0);

-- 模型（自回归）
insert or replace into user_model
  (id, provider_id, model_id, name, description, capabilities,
   input_modalities, output_modalities, endpoint_types,
   context_window, max_output_tokens, supports_streaming, parameters,
   input_modalities_explicit, is_enabled, order_key)
values
  ('local-llama::pangu-diffusion-q4km', 'local-llama',
   'pangu-diffusion-q4km', '盘古 7B 自回归', '双解码之一：标准自回归',
   '["function_calling","vision"]', '["text","image"]', '["text"]',
   '["openai-chat-completions"]', 32768, 8192, 1,
   '{"max_tokens":8192,"temperature":0.6,"top_p":0.95}', 1, 1, 0);

-- 模型（扩散）
insert or replace into user_model
  (id, provider_id, model_id, name, description, capabilities,
   input_modalities, output_modalities, endpoint_types,
   context_window, max_output_tokens, supports_streaming, parameters,
   input_modalities_explicit, is_enabled, order_key)
values
  ('pangu-diffusion::pangu-diffusion-7b', 'pangu-diffusion',
   'pangu-diffusion-7b', '盘古扩散 7B', '双解码之二：块扩散',
   '["function_calling","vision"]', '["text","image"]', '["text"]',
   '["openai-chat-completions"]', 32768, 8192, 1,
   '{"max_tokens":8192,"temperature":0}', 1, 1, 0);
```

### 关于 max_tokens

`max_tokens` 必须设 **8192**，不能用默认的 512。

盘古的 chat template 只有 5 个角色标记（`[unused9]系统：` / `用户：` / `助手：` / `工具：` / `方法：`），**没有 think / nothink 开关**，每次回答都会先输出一段思考链（`首先，用户的问题是…`），再给正式答案。这段思考用 prompt 改不掉——系统提示、few-shot 全都试过，它照旧思考。

所以 `max_tokens` 必须留够，否则预算被思考链吃光、正式答案一个字都出不来。

实测（`用一句话介绍你自己`）：

| max_tokens | 输出 | 表现 |
|---|---|---|
| 128 | 228 字节 | 只有思考链，预算用完即停 |
| 512 | 1288 字节 | 思考链 + 完整答案，模型自然结束 |
| 2048 | 1288 字节 | 同上（模型自己会停，不会跑满 2048） |
| **8192** | 最长 11663 字节 | 画 SVG 动画 / 写长代码也够用 |

代价：最坏情况单次生成 8192 token，按 11 tok/s 约 12 分钟。实际盘古通常 200~600 token 就停（20~60 秒），只有画图/长代码才会跑满。

`max_output_tokens` 同步设 8192（模型原生上限，防止客户端提前截断）。

---

## 四、验证

### 1. provider 能连上

Cherry 设置里点「检查连接」，或者：

```bash
curl http://127.0.0.1:8765/v1/models
```

应该看到：

```json
{
  "object": "list",
  "data": [
    {"id": "pangu-diffusion-q4km", "object": "model", "owned_by": "local"}
  ]
}
```

**注意**：`Xiaomi-OCR-0` 不在这个列表里 —— 它是预处理，不是模型。

### 2. 纯文字对话

新建会话 → 选 `盘古 7B 自回归` → 发「1+1等于几？只回答数字」

预期：`2`（可能前面有思考链，取决于 `enable_thinking`）

### 3. 图片识别

拖一张带文字的截图进聊天框 → 发「这张图里写了什么？」

预期日志（服务端）：

```
[ocr] 已加载，用时 1.8s
[v1-ocr] OCR 转文字
[v1] model=pangu-diffusion-q4km stream=False max_tokens=8192 msgs=1 tools=0
```

### 4. 工具调用

需要 Cherry 的 MCP 已配置。发「读一下 D:\work\config.txt」→ 模型应该调 `read_file`。

---

## 五、常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| 模型下拉框空的 | `/v1/models` 没起来 | 先 `curl` 测一下，再重启 Cherry |
| 拖图没反应 | `capabilities` 缺 `vision` | 见上面「能力开关」 |
| 图片被当路径传 | 同上 | 同上 |
| 回复是空的 | 思考链吃光 token | 服务端已默认 `enable_thinking:false` |
| 工具调不动 | `capabilities` 缺 `function_calling` | 勾上 |
| 连接测试失败 | 服务没起 / 端口错 | `netstat -ano | findstr 8765` |
| 改了配置没生效 | Cherry 没重启 | 必须重启，且要提权 |
