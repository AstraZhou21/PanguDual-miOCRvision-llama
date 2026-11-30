#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""盘古扩散模型 HTTP 代理

把 llama-diffusion-cli 的 --diffusion-server（stdin/stdout JSON 行协议）
包成 OpenAI 兼容的 /v1/chat/completions，给 Cherry Studio 等客户端用。

特性：
- 懒启动：第一个请求才加载模型（约 5 秒）
- 空闲自动卸载：DIFFUSION_IDLE_SECONDS 秒没请求就杀掉子进程，释放显存
- 流式 + 非流式都支持

环境变量：
- DIFFUSION_PORT         监听端口，默认 8090
- DIFFUSION_IDLE_SECONDS 空闲卸载秒数，默认 120
- DIFFUSION_CTX          上下文长度，默认 32768（盘古原生上限）
- DIFFUSION_UB           单次最大生成长度（= C++ 的 n_ubatch），默认 512
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

# ---------------------------------------------------------------- 路径配置
#
# 三档优先级：环境变量 > 项目目录下的默认位置 > 常见安装位置
#
#   PANGU_EXE     llama-diffusion-cli.exe 的完整路径
#   PANGU_MODEL   pangu-diffusion-q4km.gguf 的完整路径

def _first_existing(*cands):
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return ""

EXE = os.environ.get("PANGU_EXE") or _first_existing(
    os.path.join(_ROOT, "build-vulkan", "bin", "llama-diffusion-cli.exe"),
    os.path.join(_ROOT, "build-cuda", "bin", "llama-diffusion-cli.exe"),
    os.path.join(_ROOT, "build-cpu", "bin", "llama-diffusion-cli.exe"),
)

MODEL = os.environ.get("PANGU_MODEL") or _first_existing(
    os.path.join(_ROOT, "models", "gguf", "pangu-diffusion-q4km.gguf"),
)

WORKDIR = os.path.dirname(EXE) if EXE else _ROOT

# ---------------------------------------------------------------- 工具执行器
#
# 本文件不该依赖任何外部模块。下面是最小可用的工具实现，
# 与 PanguDual 项目内的 pangu_vision.py 行为一致。

def extract_tool_call(text):
    """从模型输出里提取一个工具调用，返回 (name, args) 或 None。

    支持两种格式：
      {"tool": "read_file", "args": {"path": "..."}}
      <tool_call>{"name": "read_file", "arguments": {...}}</tool_call>
    """
    if not text:
        return None
    # JSON 对象形式
    for m in re.finditer(r'\{[^{}]*"tool"\s*:\s*"([^"]+)"[^{}]*"args"\s*:\s*(\{[^{}]*\})', text, re.S):
        name, raw = m.group(1), m.group(2)
        try:
            return name, json.loads(raw)
        except Exception:
            continue
    # 宽松：任意 {"tool": ..., "args": ...}（args 可为对象或字符串）
    for m in re.finditer(r'\{.*?"tool"\s*:\s*"([^"]+)".*?"args"\s*:\s*("|\{)(.*?)(?:"|\})\s*\}', text, re.S):
        name, kind, body = m.group(1), m.group(2), m.group(3)
        try:
            args = json.loads(body if kind == "{" else '"%s"' % body.replace('"', '\\"'))
            if isinstance(args, str):
                args = json.loads(args) if args.strip().startswith("{") else {}
            return name, args
        except Exception:
            continue
    # XML 形式
    m = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            name = obj.get("name") or obj.get("tool")
            args = obj.get("arguments") or obj.get("args") or {}
            if name:
                return name, args
        except Exception:
            pass
    return None


def execute_tool(name, args):
    """执行一个工具，返回字符串结果。只支持白名单里的三个只读/受限操作。"""
    try:
        if name == "read_file":
            path = args.get("path") or args.get("file") or ""
            if not path or not os.path.isfile(path):
                return "错误：文件不存在 %s" % path
            if os.path.getsize(path) > 2 * 1024 * 1024:
                return "错误：文件超过 2 MB，拒绝读取"
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        if name == "list_dir":
            path = args.get("path") or "."
            if not os.path.isdir(path):
                return "错误：目录不存在 %s" % path
            items = sorted(os.listdir(path))[:200]
            return "\n".join(items) if items else "（空目录）"
        if name == "write_file":
            path = args.get("path") or ""
            content = args.get("content") or ""
            if not path:
                return "错误：缺 path"
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return "已写入 %s（%d 字符）" % (path, len(content))
        return "错误：不支持的工具 %s" % name
    except Exception as e:
        return "错误：%s" % e


# ---------------------------------------------------------------- OCR（可选）

OCR_URL = os.environ.get("PANGU_OCR_URL", "")     # 例如 http://127.0.0.1:8091
OCR_PROMPT = "请把这张图片里的所有文字完整提取出来，保持原有顺序和换行，不要添加任何解释。"


def _maybe_ocr(messages):
    """把 messages 里的 image_url 换成 OCR 文本。返回 (messages, note)。

    没配 PANGU_OCR_URL 或没有图片时原样返回，note 为空。
    """
    if not OCR_URL or not messages:
        return messages, ""
    imgs = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    imgs.append(part["image_url"].get("url") or "")
    if not imgs:
        return messages, ""

    texts = []
    for u in imgs:
        try:
            body = json.dumps({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": OCR_PROMPT},
                    {"type": "image_url", "image_url": {"url": u}},
                ]}],
                "max_tokens": 2048, "temperature": 0,
            }).encode()
            req = urllib.request.Request(
                OCR_URL.rstrip("/") + "/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                texts.append(json.loads(r.read())["choices"][0]["message"]["content"])
        except Exception as e:
            texts.append("（OCR 失败：%s）" % e)

    out, idx = [], 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            new_c = []
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    new_c.append({"type": "text",
                                  "text": "【图片内容（OCR 提取）】\n" + (texts[idx] if idx < len(texts) else "")})
                    idx += 1
                else:
                    new_c.append(part)
            out.append({"role": m.get("role"), "content": new_c})
        else:
            out.append(m)
    return out, "识别 %d 张图" % len(texts)


# ---------------------------------------------------------------- 运行时配置

PORT = int(os.environ.get("DIFFUSION_PORT", "8090"))
IDLE_SECONDS = int(os.environ.get("DIFFUSION_IDLE_SECONDS", "120"))
CTX = int(os.environ.get("DIFFUSION_CTX", "32768"))
UB = int(os.environ.get("DIFFUSION_UB", "512"))
KV_TYPE = os.environ.get("DIFFUSION_KV", "q8_0")   # f16 / q8_0 / q4_0

MODEL_ID = "pangu-diffusion-7b"
# 单次请求的生成长度上限。UB 是 batch（512），但生成 HTML/代码需要更多，
# 所以单独给 1024；调大只会变慢，不会爆显存（KV 是动态分配的）。
MAX_LENGTH = int(os.environ.get("DIFFUSION_MAX_TOKENS", "1024"))

_proc = None
_lock = threading.Lock()
_last_used = 0.0
_busy = 0          # 正在处理的请求数；>0 时看门狗不许卸载

# 显存装不下「自回归 + 扩散」两个模型时，启动扩散前先让自回归引擎卸载。
# 设为空串（默认）则不互斥。例：PANGU_UNLOAD_URL=http://127.0.0.1:8765/v1/unload
UNLOAD_URL = os.environ.get("PANGU_UNLOAD_URL", "")


def _log(msg):
    sys.stderr.write("[diffusion-proxy] %s\n" % msg)
    sys.stderr.flush()


def _unload_other():
    """让自回归引擎卸载模型，腾出显存。对方正在算就等它算完，最多等 90 秒。
    等不到返回 False，调用方必须放弃启动——硬顶着加载两个模型会把显存打爆。"""
    if not UNLOAD_URL:
        return True
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            req = urllib.request.Request(UNLOAD_URL, method="GET")
            with urllib.request.urlopen(req, timeout=8) as r:
                d = json.loads(r.read().decode("utf-8", "replace") or "{}")
            if d.get("busy"):
                time.sleep(2)
                continue
            _log("已让自回归卸载: %s" % json.dumps(d, ensure_ascii=False)[:120])
            return True
        except Exception as e:
            _log("自回归卸载跳过: %s" % e)
            return True
    _log("自回归一直在算，放弃启动（等它算完再试）")
    return False


def _read_line(proc):
    """从子进程的二进制 stdout 读一行，返回 str；EOF 返回 None。

    二进制模式下 readline() 按 \\n 切，不会像 TextIOWrapper 那样在
    多字节字符被切断时抛 UnicodeDecodeError。
    """
    raw = proc.stdout.readline()
    if not raw:
        return None
    return raw.decode("utf-8", "replace").rstrip("\r\n")


def _start_proc():
    """启动 C++ 子进程，返回 (proc, ready_max_length)。"""
    if not _unload_other():
        raise RuntimeError("自回归引擎正在算，显存不够同时装两个模型。等它算完再发一次。")
    cmd = [
        EXE, "-m", MODEL,
        "-c", str(CTX), "-ub", str(UB),
        # KV cache 量化：q8_0 把 KV 显存砍到 1/4，32768 上下文从 14 GB 降到 6.8 GB
        "-ctk", KV_TYPE, "-ctv", KV_TYPE,
        "-p", "x",
        "--diffusion-block-length", "32",
        "--diffusion-small-block", "8",
        "--diffusion-confidence-threshold", "0.9",
        "-ngl", "99",
        "--temp", "0",
        "--diffusion-server",
    ]
    _log("启动: %s" % " ".join(cmd[:2]))
    # 子进程崩溃时唯一的线索就在 stderr 里，不能扔 DEVNULL
    err_path = os.path.join(WORKDIR, "diffusion-child.log")
    try:
        err_fh = open(err_path, "ab", buffering=0)
    except Exception:
        err_fh = subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        cwd=WORKDIR,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=err_fh,
        # 不能用 text=True：C++ 往管道里 flush 时可能把多字节 UTF-8 字符切断，
        # TextIOWrapper 会直接抛 UnicodeDecodeError（实测 position 845-846）。
        # 改成二进制读，自己按 \n 切行再解码。
        bufsize=0,
    )
    line = _read_line(proc)
    if not line:
        proc.kill()
        raise RuntimeError("子进程没输出 ready")
    info = json.loads(line)
    _log("就绪: %s" % info)
    return proc, info.get("max_length", UB)


def _ensure_proc():
    global _proc, _last_used
    with _lock:
        if _proc is None or _proc.poll() is not None:
            _proc, _ = _start_proc()
        _last_used = time.time()
        return _proc


def _stop_proc(reason):
    global _proc
    with _lock:
        if _proc is None:
            return
        try:
            _proc.stdin.close()
        except Exception:
            pass
        try:
            _proc.wait(timeout=10)
        except Exception:
            _proc.kill()
        _proc = None
        _log("已停止（%s）" % reason)


def _watchdog():
    while True:
        time.sleep(15)
        if _proc is None:
            continue
        with _lock:
            busy = _busy
            idle = time.time() - _last_used
        # 有请求正在处理时绝不卸载：扩散一次生成可能要几分钟，
        # 按「最后一次使用时间」判断会把正在跑的进程杀掉（503 的来源）。
        if busy > 0:
            continue
        if idle >= IDLE_SECONDS:
            _stop_proc("%d 秒没请求" % IDLE_SECONDS)


def _extract_prompt(messages):
    """把 OpenAI messages 拼成一段纯文本（保留 system 和最后的 user）。

    图片块（image_url）走这里时应该已经被 OCR 换成文字了；万一没换，
    这里也不能把 base64 塞进 prompt，直接标一句占位。
    """
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            chunks = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "text":
                    chunks.append(p.get("text", ""))
                elif p.get("type") == "image_url":
                    chunks.append("【图片（未识别）】")
            content = "".join(chunks)
        if not content:
            continue
        if role == "system":
            parts.append("系统：" + str(content))
        elif role == "user":
            parts.append("用户：" + str(content))
        elif role == "assistant":
            parts.append("助手：" + str(content))
    return "\n".join(parts)


def _ask(proc, prompt, max_tokens):
    req = json.dumps({"prompt": prompt, "max_tokens": max_tokens}, ensure_ascii=False)
    try:
        proc.stdin.write((req + "\n").encode("utf-8"))
        proc.stdin.flush()
    except Exception as e:
        raise RuntimeError("子进程 stdin 写不进去（已退出？）：%s" % e)
    line = _read_line(proc)
    if not line:
        rc = proc.poll()
        # rc 为 None 说明还活着但没吐东西；有 rc 一般是被系统 OOM kill 掉的
        raise RuntimeError(
            "子进程无响应（退出码 %s）。多半是显存不够被系统杀掉，看 diffusion-child.log"
            % rc)
    return json.loads(line)


def _tools_prompt(tools):
    """把 OpenAI tools 定义转成盘古能读的纯文本清单。

    注意：块扩散倾向于把整段对话（调用+结果+结论）一口气写完，所以这里
    绝不能在提示里出现「工具：结果」这种格式示例，否则模型会照着编。
    """
    if not tools:
        return ""
    lines = [
        "你可以调用以下工具。",
        "规则：需要工具时，你的整条回复只能是下面这一行 JSON，",
        "不要写任何解释、不要写执行结果、不要写结论：",
        '{"tool": "工具名", "args": {"参数名": "值"}}',
        "",
        "可用工具：",
    ]
    for t in tools:
        fn = t.get("function") or t
        name = fn.get("name") or ""
        if not name:
            continue
        desc = (fn.get("description") or "").strip().replace("\n", " ")
        props = ((fn.get("parameters") or {}).get("properties") or {})
        args_desc = "、".join(
            "%s(%s)" % (k, (v.get("type") or "any")) for k, v in props.items()
        ) or "无参数"
        lines.append("- %s：%s；参数：%s" % (name, desc[:160], args_desc))
    lines.append("")
    lines.append("不需要工具时，直接正常回答用户问题，不要输出 JSON。")
    return "\n".join(lines)


def _cut_at_tool_echo(text):
    """块扩散会把「工具：结果」也编出来——把编造的部分砍掉，只留 JSON 之前的内容。"""
    if not text:
        return text
    for marker in ("\n工具：", "\n工具:", "工具：文件内容", "工具:文件内容"):
        i = text.find(marker)
        if i >= 0:
            return text[:i]
    return text


def _tool_loop(proc, messages, tools, max_rounds=4):
    """扩散版工具循环：每次推理都走扩散，慢但能用。

    块扩散的坑：一次生成一大块，倾向于把「调用 + 编造的结果 + 结论」全写出来，
    而且只要工具清单还在 prompt 里就会反复调。所以每次执行完工具就换一份
    不带工具清单的 prompt，只把已执行结果摆出来，逼它直接回答。

    返回 (最终文本, 步骤列表, token 数)。
    """
    base_prompt = _extract_prompt(messages)
    tprompt = _tools_prompt(tools)
    prompt = (tprompt + "\n\n" + base_prompt) if tprompt else base_prompt
    steps = []
    text = ""
    n_tok = 0
    done = []            # [(tool, result)]
    for rnd in range(max(1, max_rounds)):
        res = _ask(proc, prompt, MAX_LENGTH)
        if "error" in res:
            return text or ("模型报错：%s" % res["error"]), steps, n_tok
        text = res.get("text", "") or text
        n_tok += int(res.get("n_generated") or 0)
        if extract_tool_call is None:
            return text, steps, n_tok
        call = extract_tool_call(text)
        if not call:
            return text, steps, n_tok
        # extract_tool_call 返回 (name, args) 元组；这里必须解包，不能用 .get()
        name, args = call
        name = str(name or "")
        if not isinstance(args, dict):
            args = {}
        steps.append({"tool": name, "args": args})
        try:
            result = execute_tool(name, args) if execute_tool else "（工具不可用）"
        except Exception as e:
            result = "工具执行失败：%s" % e
        if not isinstance(result, str):
            try:
                result = json.dumps(result, ensure_ascii=False)
            except Exception:
                result = str(result)
        done.append((name, result))
        # 换掉 prompt：去掉工具清单，只摆已执行结果，明确禁止再调工具
        blocks = ["（下面这些工具已经由系统执行完毕，结果是真实的，请据此直接用中文回答用户，"
                  "不要再输出任何 JSON、不要再调用工具。）", ""]
        for i, (n2, r2) in enumerate(done):
            blocks.append("工具 %d %s 的执行结果：" % (i + 1, n2))
            blocks.append(r2[:8000])
            blocks.append("")
        blocks.append("以下是用户原始问题：")
        blocks.append(base_prompt)
        prompt = "\n".join(blocks)
    res3 = _ask(proc, prompt, MAX_LENGTH)
    if "error" not in res3:
        text = res3.get("text", "") or text
        n_tok += int(res3.get("n_generated") or 0)
    return text, steps, n_tok


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/v1/models"):
            self._send(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local",
                }],
            })
            return
        if self.path.startswith("/health"):
            self._send(200, {"status": "ok", "loaded": _proc is not None})
            return
        if self.path.startswith("/v1/unload"):
            # 反向互斥：自回归引擎要加载模型时打这里，把扩散子进程停掉。
            # 但正在算请求时不能杀——client 会看到「子进程无响应」。
            if _busy > 0:
                self._send(200, {"ok": False, "busy": True, "loaded": _proc is not None})
                return
            had = _proc is not None
            _stop_proc("外部引擎请求卸载")
            self._send(200, {"ok": True, "unloaded": had})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception as e:
            self._send(400, {"error": str(e)})
            return

        # 图片预处理：盘古是纯文本模型，收到图就用 OCR 转成文字。
        # 设 PANGU_OCR_URL 指向一个兼容的 OCR 服务（例如 PanguDual 的 8091），不设则跳过。
        messages = payload.get("messages") or []
        ocr_note = ""
        try:
            messages, ocr_note = _maybe_ocr(messages)
            if ocr_note:
                _log("OCR: %s" % ocr_note)
        except Exception as e:
            _log("OCR 失败：%s" % e)

        prompt = _extract_prompt(messages)
        max_tokens = int(payload.get("max_tokens") or 512)
        max_tokens = max(8, min(max_tokens, MAX_LENGTH))
        stream = bool(payload.get("stream"))
        tools = payload.get("tools") or []

        cid = "chatcmpl-" + uuid.uuid4().hex[:24]

        def chunk(delta, finish=None):
            obj = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.flush()

        # 流式请求：先把响应头和一个空 role chunk 发出去，让客户端知道连接是活的；
        # 块扩散一次要算 60~200 秒，中间不发任何字节的话客户端（Cherry）会判定超时断开。
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            _hb_stop = threading.Event()

            def _heartbeat():
                while not _hb_stop.wait(8.0):
                    try:
                        chunk({"content": ""})
                    except Exception:
                        break

            try:
                chunk({"role": "assistant", "content": ""})
            except Exception:
                return
            threading.Thread(target=_heartbeat, daemon=True).start()
        else:
            _hb_stop = None

        try:
            global _busy, _last_used
            with _lock:
                _busy += 1
                _last_used = time.time()
            try:
                proc = _ensure_proc()
                t0 = time.time()
                if tools and extract_tool_call is not None:
                    text, steps, n = _tool_loop(proc, messages, tools)
                    res = {"text": text, "n_generated": n}
                    _log("tools=%d steps=%d %s" % (
                        len(tools), len(steps),
                        " ".join("%s%s" % (s["tool"], json.dumps(s["args"], ensure_ascii=False)[:80])
                                 for s in steps)))
                else:
                    res = _ask(proc, prompt, max_tokens)
                elapsed = time.time() - t0
            finally:
                with _lock:
                    _busy -= 1
                    _last_used = time.time()
        except Exception as e:
            if _hb_stop is not None:
                _hb_stop.set()
                try:
                    chunk({"content": "\n[错误] " + str(e)})
                    chunk({}, "stop")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
                return
            self._send(503, {"error": {"message": str(e), "type": "proxy_error"}})
            return
        finally:
            if _hb_stop is not None:
                _hb_stop.set()

        if "error" in res:
            if stream:
                try:
                    chunk({"content": "[错误] " + str(res["error"])})
                    chunk({}, "stop")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
                return
            self._send(400, {"error": {"message": res["error"], "type": "model_error"}})
            return

        text = res.get("text", "")
        n = res.get("n_generated", 0)
        _log("prompt=%d tok, out=%d tok, %.1fs" % (len(prompt), n, elapsed))

        if not stream:
            self._send(200, {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": len(prompt),
                    "completion_tokens": n,
                    "total_tokens": len(prompt) + n,
                },
            })
            return

        try:
            if text:
                chunk({"content": text})
            chunk({}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except Exception as e:
            _log("流式发送失败：%s" % e)


def main():
    if not os.path.exists(EXE):
        _log("找不到 %s" % EXE)
        return 1
    if not os.path.exists(MODEL):
        _log("找不到 %s" % MODEL)
        return 1
    threading.Thread(target=_watchdog, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    _log("HTTP 就绪 http://127.0.0.1:%d/v1  (model=%s, idle=%ds)" % (PORT, MODEL_ID, IDLE_SECONDS))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _stop_proc("退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
