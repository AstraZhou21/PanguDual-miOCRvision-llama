#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PanguDual · 视觉预处理 + 自回归路由。

把「纯文本模型 + 图片」这件事做成透明的一层：

    POST /v1/chat/completions
    → 请求里有 image_url 且模型没有 mmproj？
    → 先 OCR 成文字，把 image 块替换成文本块
    → 再转发给 llama-server（盘古）

OCR 不是模型：不出现在 /v1/models，180 秒空闲自动卸载。

用法：
    python pangu_vision.py --serve            # 起 8765 服务（加载模型按需）
    python pangu_vision.py --ocr 图片.png     # 单独跑一次 OCR（调试用）
    python pangu_vision.py --check            # 检查模型文件和环境

环境变量：
    PANGU_GGUF_DIR        GGUF 目录（默认 ./models/gguf）
    PANGU_LLAMA_SERVER    llama-server.exe 路径（默认 ./bin/llama-server.exe）
    PANGU_HOST            监听地址（默认 127.0.0.1）
    PANGU_PORT            主服务端口（默认 8765）
    OCR_PORT              OCR 端口（默认 8091）
    OCR_IDLE_SECONDS      OCR 空闲卸载秒数（默认 180）
    PANGU_CTX             默认上下文（默认 32768）
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ── 配置 ────────────────────────────────────────────────────────────────
GGUF_DIR = os.environ.get("PANGU_GGUF_DIR", os.path.join(ROOT, "models", "gguf"))
LLAMA_SERVER = os.environ.get("PANGU_LLAMA_SERVER",
                              os.path.join(ROOT, "bin", "llama-server.exe"))
HOST = os.environ.get("PANGU_HOST", "127.0.0.1")
PORT = int(os.environ.get("PANGU_PORT", "8765"))
CTX = int(os.environ.get("PANGU_CTX", "32768"))

OCR_FILE = "Xiaomi-OCR-0.Q4_K_M.gguf"
OCR_MMPROJ_FILE = "Xiaomi-OCR-0.mmproj-bf16.gguf"
OCR_PORT = int(os.environ.get("OCR_PORT", "8091"))
OCR_IDLE = int(os.environ.get("OCR_IDLE_SECONDS", "180"))

MAIN_MODEL = "pangu-diffusion-q4km"
MAIN_FILE = "pangu-diffusion-q4km.gguf"

# 有视觉能力的模型 → 配套 mmproj。没写在这里的都是纯文本模型，走 OCR。
MODEL_MMPROJ = {
    # "qwen3.5-9b-uncensored.gguf": "mmproj-qwen3.5-9b-unc.gguf",
}

_LLM = {"proc": None, "model": None, "last": 0.0, "busy": 0}
_OCR = {"proc": None, "last": 0.0, "busy": 0}
_LOCK = threading.Lock()
_OCR_LOCK = threading.Lock()


# ── 工具 ────────────────────────────────────────────────────────────────
def _log(msg):
    sys.stderr.write(msg.rstrip() + "\n")
    sys.stderr.flush()


def _http_json(url, body=None, timeout=600, method=None):
    if body is None:
        req = urllib.request.Request(url, method=method or "GET")
    else:
        req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                     headers={"Content-Type": "application/json"},
                                     method=method or "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _wait_ready(base, proc, timeout, label, log_hint=""):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("%s 启动失败（退出码 %s）%s" % (label, proc.returncode, log_hint))
        try:
            d = _http_json(base + "/health", timeout=2)
            if str(d.get("status")) == "ok":
                _log("[%s] 已加载，用时 %.1fs" % (label, time.time() - t0))
                return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError("%s 加载超时（>%ds）%s" % (label, timeout, log_hint))


def _spawn(args, log_name):
    log_path = os.path.join(ROOT, log_name)
    fh = open(log_path, "ab", buffering=0)
    flags = 0x08000000 if os.name == "nt" else 0   # CREATE_NO_WINDOW
    proc = subprocess.Popen(args, stdout=fh, stderr=fh, creationflags=flags)
    return proc, log_path


# ── 模型 ────────────────────────────────────────────────────────────────
def _gguf_path(model):
    if not model:
        return None
    if model.lower().endswith(".gguf") and os.path.isfile(model):
        return model
    cand = os.path.join(GGUF_DIR, model if model.lower().endswith(".gguf") else model + ".gguf")
    return cand if os.path.isfile(cand) else None


def _mmproj_for(path):
    mp = MODEL_MMPROJ.get(os.path.basename(path))
    if mp:
        full = os.path.join(GGUF_DIR, mp)
        if os.path.isfile(full):
            return full
    return None


def _model_has_vision(model):
    path = _gguf_path(model)
    return bool(path and _mmproj_for(path))


def _list_models():
    out = []
    if os.path.isdir(GGUF_DIR):
        for fn in sorted(os.listdir(GGUF_DIR)):
            low = fn.lower()
            if not low.endswith(".gguf") or low.startswith("mmproj-"):
                continue
            if low.startswith("xiaomi-ocr"):
                continue          # OCR 不是对话模型，不对外暴露
            if low == "bge-m3.gguf":
                continue
            out.append({"id": fn[:-5], "object": "model", "owned_by": "local"})
    return out


# ── llama-server（主模型） ───────────────────────────────────────────────
def llama_stop():
    proc = _LLM.get("proc")
    _LLM["proc"] = None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def llama_start(model, ctx=None, timeout=240):
    """确保 llama-server 加载了 model；换了模型就重启。"""
    with _LOCK:
        path = _gguf_path(model)
        if not path:
            exist = sorted(os.listdir(GGUF_DIR)) if os.path.isdir(GGUF_DIR) else ["（目录不存在）"]
            raise RuntimeError("找不到模型：%s。%s 里有：%s"
                               % (model, GGUF_DIR, ", ".join(exist)))
        if _LLM["proc"] is not None and _LLM["proc"].poll() is None and _LLM["model"] == model:
            _LLM["last"] = time.time()
            return
        llama_stop()
        if not os.path.isfile(LLAMA_SERVER):
            raise RuntimeError("找不到 llama-server.exe：%s" % LLAMA_SERVER)
        args = [LLAMA_SERVER, "-m", path,
                "-c", str(int(ctx or CTX)),
                "-ngl", "99",
                "--parallel", "1",       # 默认 4 槽位会把 KV 放大 4 倍
                "--host", HOST, "--port", str(PORT),
                "--no-webui", "--jinja"]
        mp = _mmproj_for(path)
        if mp:
            args += ["--mmproj", mp, "--image-min-tokens", "1024", "--no-mmproj-offload"]
        proc, log_path = _spawn(args, "llama-server.log")
        _LLM["proc"], _LLM["model"] = proc, model
        _wait_ready("http://%s:%d" % (HOST, PORT), proc, timeout, "llama",
                    log_hint="，看 %s" % log_path)
        _LLM["last"] = time.time()


def _llama_idle_watchdog():
    while True:
        time.sleep(15)
        try:
            if (_LLM.get("proc") and not _LLM.get("busy")
                    and time.time() - float(_LLM.get("last") or 0) > 300):
                llama_stop()
                _log("[llama] 已停止（300 秒没调用）")
        except Exception:
            pass


# ── OCR ────────────────────────────────────────────────────────────────
def _ocr_available():
    return (os.path.isfile(os.path.join(GGUF_DIR, OCR_FILE))
            and os.path.isfile(os.path.join(GGUF_DIR, OCR_MMPROJ_FILE)))


def _ocr_ready(timeout=2.0):
    proc = _OCR.get("proc")
    if proc is None or proc.poll() is not None:
        return False
    try:
        return str(_http_json("http://127.0.0.1:%d/health" % OCR_PORT, timeout=timeout)
                   .get("status")) == "ok"
    except Exception:
        return False


def _ocr_stop(why=""):
    proc = _OCR.get("proc")
    _OCR["proc"] = None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    if why:
        _log("[ocr] 已停止（%s）" % why)


def _ocr_start(timeout=180):
    with _OCR_LOCK:
        if _ocr_ready():
            _OCR["last"] = time.time()
            return
        if not _ocr_available():
            raise RuntimeError("OCR 模型没下载：%s / %s" % (OCR_FILE, OCR_MMPROJ_FILE))
        _ocr_stop()
        args = [LLAMA_SERVER,
                "-m", os.path.join(GGUF_DIR, OCR_FILE),
                "--mmproj", os.path.join(GGUF_DIR, OCR_MMPROJ_FILE),
                "-c", "4096", "-ngl", "99", "--parallel", "1",
                "--host", HOST, "--port", str(OCR_PORT),
                "--no-webui", "--jinja"]
        proc, log_path = _spawn(args, "ocr-server.log")
        _OCR["proc"] = proc
        _wait_ready("http://%s:%d" % (HOST, OCR_PORT), proc, timeout, "ocr",
                    log_hint="，看 %s" % log_path)
        _OCR["last"] = time.time()


def ocr_image(b64, prompt_text="请把这张图片里的所有文字完整提取出来，保持原有顺序和换行，不要添加任何解释。"):
    """把一张 base64 图片转成文字。"""
    _ocr_start()
    url = b64 if b64.startswith("data:") else ("data:image/jpeg;base64," + b64)
    body = {
        "model": OCR_FILE[:-5],
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": prompt_text},
        ]}],
        "max_tokens": 2048,
        "temperature": 0,
    }
    _OCR["busy"] = int(_OCR.get("busy") or 0) + 1
    try:
        d = _http_json("http://127.0.0.1:%d/v1/chat/completions" % OCR_PORT, body, timeout=300)
        return ((d.get("choices") or [{}])[0].get("message", {}) or {}).get("content", "") or ""
    finally:
        _OCR["busy"] = max(0, int(_OCR.get("busy") or 0) - 1)
        _OCR["last"] = time.time()


def _ocr_watchdog():
    while True:
        time.sleep(15)
        try:
            if (_OCR.get("proc") and not _OCR.get("busy")
                    and time.time() - float(_OCR.get("last") or 0) > OCR_IDLE
                    and not _LLM.get("busy")):
                _ocr_stop("%d 秒没调用" % OCR_IDLE)
        except Exception:
            pass


# ── 图片预处理 ───────────────────────────────────────────────────────────
def payload_images(messages):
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


def replace_images_with_text(messages, texts):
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


def _fetch_image(u):
    """http(s) 图片拉成 data: base64。"""
    if u.startswith("data:") or not u.startswith("http"):
        return u
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
        ctype = r.headers.get("Content-Type") or "image/jpeg"
    return "data:%s;base64,%s" % (ctype.split(";")[0], base64.b64encode(raw).decode("ascii"))


def ocr_messages_if_needed(model, messages):
    """纯文本模型 + 带图片 → 先 OCR 转文字；多模态模型原样返回。

    返回 (新 messages, 是否走过 OCR, 说明)。
    """
    imgs = payload_images(messages)
    if not imgs:
        return messages, False, ""
    if _model_has_vision(model):
        return messages, False, "模型自带视觉，直接传图"
    if not _ocr_available():
        return replace_images_with_text(
            messages, ["（OCR 模型未安装，无法识别图片内容）"] * len(imgs)), True, "OCR 未安装"
    texts = []
    for u in imgs:
        try:
            texts.append(ocr_image(_fetch_image(u)))
        except Exception as e:
            texts.append("（OCR 失败：%s）" % e)
    return replace_images_with_text(messages, texts), True, "OCR 转文字"


# ── HTTP 服务 ────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        _log("[http] " + (fmt % args))

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def do_GET(self):
        if self.path in ("/", "/health"):
            self._json(200, {"status": "ok", "model": _LLM.get("model"),
                             "ocr_loaded": bool(_OCR.get("proc"))})
            return
        if self.path == "/v1/models":
            self._json(200, {"object": "list", "data": _list_models()})
            return
        self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            self._send(404, "not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            self._json(400, {"error": {"message": "请求体不是合法 JSON"}})
            return

        model = payload.get("model") or MAIN_MODEL
        if not payload.get("chat_template_kwargs"):
            # 思考链会把 max_tokens 吃光、正文直接空，默认关
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            new_msgs, used, why = ocr_messages_if_needed(model, payload.get("messages") or [])
            if used:
                payload["messages"] = new_msgs
                _log("[v1-ocr] %s" % why)
        except Exception as e:
            _log("[v1-ocr] 预处理失败（继续按原样转发）：%s" % e)

        try:
            llama_start(model, payload.get("num_ctx"))
            _LLM["busy"] = int(_LLM.get("busy") or 0) + 1
        except Exception as e:
            self._json(503, {"error": {"message": "加载模型失败：%s" % e}})
            return

        try:
            req = urllib.request.Request(
                "http://%s:%d/v1/chat/completions" % (HOST, PORT),
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                body = r.read()
            self._send(200, body)
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read() or b"{}")
        except Exception as e:
            self._json(503, {"error": {"message": "转发失败：%s" % e}})
        finally:
            _LLM["busy"] = max(0, int(_LLM.get("busy") or 0) - 1)
            _LLM["last"] = time.time()


# ── CLI ────────────────────────────────────────────────────────────────
def _check():
    print("GGUF 目录 : %s" % GGUF_DIR)
    print("llama-server: %s  %s" % (LLAMA_SERVER, "✅" if os.path.isfile(LLAMA_SERVER) else "❌"))
    for fn in (MAIN_FILE, OCR_FILE, OCR_MMPROJ_FILE):
        p = os.path.join(GGUF_DIR, fn)
        ok = os.path.isfile(p)
        size = "%.1f GB" % (os.path.getsize(p) / 2**30) if ok else "缺失"
        print("  %-40s %s  %s" % (fn, "✅" if ok else "❌", size))
    print()
    print("模型列表（对外暴露）:")
    for m in _list_models():
        print("  ", m["id"])


def _ocr_cli(path):
    raw = open(path, "rb").read()
    b64 = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    t0 = time.time()
    text = ocr_image(b64)
    print("耗时 %.1fs" % (time.time() - t0))
    print("---")
    print(text)


def main():
    ap = argparse.ArgumentParser(description="PanguDual: 盘古 + OCR 视觉预处理")
    ap.add_argument("--serve", action="store_true", help="起 HTTP 服务")
    ap.add_argument("--check", action="store_true", help="检查环境")
    ap.add_argument("--ocr", metavar="IMAGE", help="单独跑一次 OCR")
    a = ap.parse_args()

    if a.check:
        _check()
        return
    if a.ocr:
        _ocr_cli(a.ocr)
        return
    if not a.serve:
        ap.print_help()
        return

    threading.Thread(target=_llama_idle_watchdog, daemon=True).start()
    threading.Thread(target=_ocr_watchdog, daemon=True).start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print("PanguDual 已启动")
    print("  地址: http://%s:%d" % (HOST, PORT))
    print("  GGUF: %s" % GGUF_DIR)
    print("  OCR : 按需（%d）" % OCR_PORT)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        llama_stop()
        _ocr_stop()


if __name__ == "__main__":
    main()
