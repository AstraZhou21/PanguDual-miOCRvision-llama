#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""盘古扩散按需启动守护器。

常驻内存只有几 MB，自己不加载模型。Cherry 第一次请求时才拉起
llama-diffusion-cli.exe（真实服务在 8093），之后原样转发。

CLI 自己带空闲退出（DIFFUSION_IDLE_SECONDS），到时间 process 自杀，
守护器下次收到请求再拉起来。工具调用 / OCR / 思考全在 CLI 里做，
这里一行业务逻辑都没有 —— 只是把 8092 的流量搬到 8093。

环境变量：
  DAEMON_PORT   对外端口（默认 8092，Cherry 指向这个）
  CHILD_PORT    子进程端口（默认 8093）
  PANGU_EXE     llama-diffusion-cli.exe 路径
  PANGU_MODEL   gguf 路径
  DIFFUSION_CTX 上下文（默认 32768）
  DIFFUSION_IDLE_SECONDS 空闲多久退出（默认 180）
"""
import http.client
import base64
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import zhou_ruler

# ---------------------------------------------------------------- 配置
HOST = "127.0.0.1"
DAEMON_PORT = int(os.environ.get("DAEMON_PORT", "8092"))
CHILD_PORT = int(os.environ.get("CHILD_PORT", "8093"))
CTX = os.environ.get("DIFFUSION_CTX", "32768")
IDLE = os.environ.get("DIFFUSION_IDLE_SECONDS", "180")

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CANDIDATES_EXE = [
    os.environ.get("PANGU_EXE", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "llama.cpp", "build-vulkan", "bin", "llama-diffusion-cli.exe"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "llama.cpp", "build-cpu", "bin", "llama-diffusion-cli.exe"),
]
_CANDIDATES_MODEL = [
    os.environ.get("PANGU_MODEL", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gguf", "pangu-diffusion-q4km.gguf"),
]


def _first(paths):
    for p in paths:
        if p and os.path.isfile(p):
            return p
    return ""


EXE = _first(_CANDIDATES_EXE)
MODEL = _first(_CANDIDATES_MODEL)
UNLOAD_URL = os.environ.get("PANGU_UNLOAD_URL", "http://127.0.0.1:8765/v1/unload")

# ---- OCR（Xiaomi-OCR-0，8091）----
# 盘古是纯文本模型，图片必须先 OCR 成文字。CLI 里写死了调 8091，
# 所以这里负责「请求带图片时把 8091 拉起来」。
OCR_PORT = int(os.environ.get("OCR_PORT", "8091"))
OCR_IDLE = os.environ.get("OCR_IDLE_SECONDS", "180")
_LLAMA_SERVER = _first([
    os.environ.get("LLAMA_SERVER_EXE", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "llama", "llama-server.exe"),
])
_OCR_M = _first([
    os.environ.get("OCR_MODEL", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gguf", "Xiaomi-OCR-0.Q4_K_M.gguf"),
])
_OCR_MM = _first([
    os.environ.get("OCR_MMPROJ", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "gguf", "Xiaomi-OCR-0.mmproj-bf16.gguf"),
])
_ocr_proc = None
_ocr_lock = threading.Lock()

_proc = None
_lock = threading.Lock()
_last = [0.0]
_busy = [0]


_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diffusion-daemon.log")


def log(msg):
    line = "[daemon %s] %s" % (time.strftime("%H:%M:%S"), msg)
    # pythonw 下 sys.stderr 是 None，直接 write 会崩
    try:
        if sys.stderr is not None:
            sys.stderr.write(line + "\n")
            sys.stderr.flush()
    except Exception:
        pass
    # 用 os.open + O_APPEND 一次写完，避免 open() 撞上别人读文件时的共享冲突
    # （Windows 上 Get-Content 占着文件会让 open("a") 抛 PermissionError，
    #   原来被 except: pass 吞掉 —— 表现为「日志时有时无」）。
    for _ in range(3):
        try:
            _fd = os.open(_LOG_FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0))
            try:
                os.write(_fd, (line + "\n").encode("utf-8", "replace"))
            finally:
                os.close(_fd)
            break
        except Exception:
            time.sleep(0.05)


# ---------------------------------------------------------------- 子进程
def child_alive(timeout=1.0):
    try:
        with urllib.request.urlopen("http://%s:%d/health" % (HOST, CHILD_PORT), timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def unload_other():
    """让 8765 的自回归引擎卸载，两个模型装不进 8 GB 显存。"""
    if not UNLOAD_URL:
        return
    for _ in range(45):  # 最多等 90 秒
        try:
            with urllib.request.urlopen(UNLOAD_URL, timeout=5) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            if d.get("busy"):
                log("自回归在算，等 2 秒再试")
                time.sleep(2)
                continue
            log("已卸载自回归：%s" % d)
            return
        except Exception as e:
            log("卸载请求失败（对方可能没跑）：%s" % e)
            return
    log("自回归一直忙，硬着头皮启动")


# ---------------------------------------------------------------- OCR
def ocr_alive(timeout=1.0):
    try:
        with urllib.request.urlopen("http://%s:%d/health" % (HOST, OCR_PORT), timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def start_ocr():
    """拉起 8091 的 Xiaomi-OCR-0。盘古纯文本，图片必须靠它转成文字。"""
    global _ocr_proc
    if not _LLAMA_SERVER:
        raise RuntimeError("找不到 llama-server.exe，设 LLAMA_SERVER_EXE")
    if not _OCR_M or not _OCR_MM:
        raise RuntimeError("找不到 Xiaomi-OCR-0 模型文件，设 OCR_MODEL / OCR_MMPROJ")

    args = [_LLAMA_SERVER, "-m", _OCR_M, "--mmproj", _OCR_MM,
            "-c", "4096", "-ngl", "99", "--parallel", "1",
            "--host", HOST, "--port", str(OCR_PORT), "--no-webui", "--jinja"]
    _logdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projects",
                           "PanguDual-miOCRvision-llama", "logs")
    if not os.path.isdir(_logdir):
        _logdir = os.path.dirname(os.path.abspath(__file__))
    _cl = open(os.path.join(_logdir, "ocr.log"), "ab", 0)
    _cl.write(("\n===== spawn %s =====\n" % time.strftime("%Y-%m-%d %H:%M:%S")).encode())
    _flags = 0x08000000 if os.name == "nt" else 0
    _ocr_proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=_cl,
                                 creationflags=_flags)
    log("OCR 子进程 PID %d 启动中…" % _ocr_proc.pid)

    t0 = time.time()
    while time.time() - t0 < 120:
        if ocr_alive(1.0):
            log("OCR 就绪，用时 %.1f 秒" % (time.time() - t0))
            return
        if _ocr_proc.poll() is not None:
            raise RuntimeError("OCR 刚启动就退出了（退出码 %s），看 ocr.log" % _ocr_proc.returncode)
        time.sleep(0.4)
    raise RuntimeError("OCR 120 秒没就绪")


def ensure_ocr():
    with _ocr_lock:
        if ocr_alive():
            return
        log("请求带图片，拉起 OCR")
        start_ocr()


def stop_ocr(why=""):
    global _ocr_proc
    with _ocr_lock:
        if _ocr_proc is None:
            return
        try:
            _ocr_proc.terminate()
            _ocr_proc.wait(timeout=8)
        except Exception:
            try:
                _ocr_proc.kill()
            except Exception:
                pass
        _ocr_proc = None
        log("OCR 已停止%s" % (("（%s）" % why) if why else ""))


def _img_url_of(part):
    """从一个 content part 里抠出图片 URL。

    Cherry Studio 实测发的是这种（不是 OpenAI 标准的 image_url）：
        {"type":"file","mediaType":"image/jpeg",
         "url":"file:///C:/Users/HP/AppData/Roaming/CherryStudio/Data/Files/xxx.jpg",
         "filename":"图片1.jpg"}
    所以三种都认：image_url / image / file(mediaType 以 image/ 开头)。
    """
    if not isinstance(part, dict):
        return ""
    tp = part.get("type")
    if tp == "image_url":
        iu = part.get("image_url")
        if isinstance(iu, dict):
            return iu.get("url", "") or ""
        return iu or ""
    if tp in ("image", "input_image"):
        for k in ("image_url", "url", "data", "source"):
            v = part.get(k)
            if isinstance(v, dict):
                v = v.get("url") or v.get("data") or ""
            if v:
                return v
        return ""
    if tp == "file":
        mt = (part.get("mediaType") or "").lower()
        if mt.startswith("image/"):
            return part.get("url", "") or ""
        return ""
    return ""


def _file_or_http_to_b64(url, timeout=30):
    """把 file:// / 本地路径 / http(s):// 转成 data:image/...;base64,..."""
    try:
        if url.startswith("file://"):
            path = url[7:]
            if path.startswith("/") and len(path) > 2 and path[2] == ":":
                path = path[1:]
            path = urllib.parse.unquote(path)
            with open(path, "rb") as f:
                data = f.read()
        elif url.startswith(("http://", "https://")):
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = r.read()
        else:
            return url          # 当成本地路径试一下
    except Exception as e:
        log("图片取不到 %s：%s" % (url[:60], e))
        return url

    ext = os.path.splitext(url.split("?")[0])[1].lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}.get(ext, "image/png")
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())


def _norm_images(payload):
    """Cherry / 各家客户端传图片有三种写法，统一转成 data: base64。
    1) content 数组里 {type:image_url, image_url:{url}}
    2) content 数组里 {type:image, ...}（图在 image_url / source / data）
    3) messages[n].images 独立数组
    CLI 只会 base64 解码，喂它 file:// 或 http:// 会静默失败（实测 ocr=0）。"""
    n = 0
    for m in (payload.get("messages") or []):
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                url = _img_url_of(p)
                if url and not url.startswith("data:"):
                    p.clear()
                    p["type"] = "image_url"
                    p["image_url"] = {"url": _file_or_http_to_b64(url)}
                    n += 1
        imgs = m.get("images")
        if isinstance(imgs, list) and imgs:
            if not isinstance(c, list):
                c = []
                m["content"] = c
            for u in imgs:
                if isinstance(u, dict):
                    u = u.get("url") or u.get("data") or ""
                if not u:
                    continue
                c.append({"type": "image_url",
                          "image_url": {"url": u if u.startswith("data:") else _file_or_http_to_b64(u)}})
                n += 1
    return n


def _cut_repeats(txt, min_len=4, max_len=120, keep=2):
    """砍掉「同一段话反复出现」的尾巴，只留前 keep 次。

    OCR 模型（Xiaomi-OCR-0）在贪心下遇到认不准的公式会原地复读，
    实测输出变成
        s = x²/3 + x²/3 + ... （同一项重复几十次）
    这串垃圾喂给盘古，盘古也会跟着复读同一句。所以在 OCR 出口就砍掉。

    做法：从短到长找「末尾正好重复 >=3 次的最短单元」，保留前 keep 次。
    """
    if not txt:
        return txt
    for unit_len in range(min_len, min(max_len, len(txt) // 3) + 1):
        unit = txt[-unit_len:]
        if not unit.strip():
            continue
        i = len(txt) - unit_len
        cnt = 1
        while i - unit_len >= 0 and txt[i - unit_len:i] == unit:
            cnt += 1
            i -= unit_len
        if cnt >= 3:
            return txt[:i + unit_len * keep].rstrip() + " …"
    return txt


def _ocr_one(data_url, timeout=60):
    """直接打 8091 的 Xiaomi-OCR-0，把图片转成文字。"""
    log("OCR 开始，图 %.1f KB" % (len(data_url) / 1024.0))
    _t0 = time.time()
    # temperature 别给 0：贪心遇到认不准的公式会无限复读同一段（实测复读「x²/3 +」几十次）。
    _t = os.environ.get("OCR_TEMP", "0.2")
    try:
        body = json.dumps({
            "model": "Xiaomi-OCR-0", "temperature": float(_t), "max_tokens": 1536,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "请把这张图片里的所有文字完整提取出来，保持原有顺序和换行，不要添加任何解释。"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
        }).encode("utf-8")
        req = urllib.request.Request("http://%s:%d/v1/chat/completions" % (HOST, OCR_PORT),
                                     data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
        _txt = (d["choices"][0]["message"].get("content") or "").strip()
        _before = len(_txt)
        _txt = _cut_repeats(_txt)
        if len(_txt) != _before:
            log("OCR 复读已截断：%d → %d 字" % (_before, len(_txt)))
        log("OCR 完成，%.1f 秒 / %d 字" % (time.time() - _t0, len(_txt)))
        return _txt
    except Exception as e:
        log("OCR 单张失败（%.1f 秒）：%s" % (time.time() - _t0, e))
        return ""


def _postprocess(text):
    """对模型输出做最后一道清洗 —— 走 ZhouRuler 的输出规则链。

    踩坑：块扩散在收尾阶段会退化成「同一字符/同一短句无限重复」
    （实测出现过 211 字符里 190 个逗号，也见过整屏 `，，，，，，，，，`）。

    以前这里内联一份 _cut_repeats，现在统一交给 ZhouRuler 的
    clean_output()：它在 rules/*_output.json 里是 `cut_terminal_repeat` 规则，
    用户改 JSON 就能调 min_len / keep，不用改代码。
    """
    if not text:
        return text
    out = text
    try:
        eng = zhou_ruler.get_engine(log=log)
        wm = zhou_ruler.WorkingMemory(text="")
        out2 = eng.clean_output(wm, out)
        if out2 != out:
            log("ZhouRuler 清洗输出：%d → %d 字（触发 %s）" % (len(out), len(out2), wm.fired))
            # 万一被删光了，把原文打出来，否则根本不知道是哪条正则干的
            if not out2 and out:
                log("⚠ 清洗把 %d 字删光了，原文：%r" % (len(out), out[:200]))
        out = out2
    except Exception as e:
        # 规则引擎出任何问题都不能让回答挂掉，退回内联兜底
        log("ZhouRuler 清洗出错，用内联兜底：%s" % e)
        out = _cut_repeats(out, min_len=1, max_len=80, keep=2)
    return _extract_code(out)



def _extract_code(text):
    """把「前面一大段思考、后面才是代码」里的代码部分抠出来。

    盘古 R-7B-Diffusion 的思考链关不掉（chat_template 里没有 nothink 开关），
    回答「写个 C 程序」时会先用几百字分析题目、再给代码。Cherry 里直接看
    就是一屏辩论。

    这里只在「确实找到代码」时才裁剪 —— 找不到就原样返回，
    免得把正常的纯文本回答（比如问它 1+1）也砍掉。

    识别三种起始标记，取最靠前的那个：
      1) ```c / ```cpp / ```  代码围栏
      2) #include               C/C++ 头文件
      3) int main(              C 主函数
    """
    if not text or len(text) < 200:
        return text
    cand = []
    for marker in ("```c", "```cpp", "```"):
        i = text.find(marker)
        if i >= 0:
            cand.append(i)
    for marker in ("#include", "int main("):
        i = text.find(marker)
        if i >= 0:
            cand.append(i)
    if not cand:
        return text
    cut = min(cand)
    # 只有真的在「后半段」才算思考链；开头就是代码的不动
    if cut < 60 or cut < len(text) * 0.05:
        return text
    head = text[:cut]
    tail = text[cut:]
    log("裁掉思考链：%d 字（保留代码 %d 字）" % (len(head), len(tail)))
    return tail

def _ocr_text_block(txt):
    """OCR 出来的原文往 prompt 里塞时的包装。

    踩坑记录：直接写「【图片内容（OCR 提取）】」时，盘古会把 OCR 的
    LaTeX/公式碎片当成「题目有笔误」，然后整段陷入
    「但k的值未给出，可能需要用户输入 / 这里可能存在问题，需要进一步确认」
    的死循环（块扩散对这种重复特别没有自纠能力）。
    所以这里把话说死：这是原文、可能有识别误差、别评论题目、直接照做。
    """
    return (
        "图片里的文字如下：\n"
        "---\n" + txt + "\n---\n"
        "直接完成上面图片里的任务。\n"
        "只输出代码和必要的简要说明，不要复述题目。\n"
        "如果公式/数字看不清或者前后对不上，就只问一句话让用户重发，"
        "不要自己推测「应该是…」——正文里已经写明了「遇到含糊的题要反问」。"
    )


def _ocr_messages(obj):
    """守护器自己把图片换成文字，不让 CLI 去猜图片格式。
    CLI 那边的图片解析实测 ocr=0（Cherry 传的格式它认不出来），
    所以这里接管：找到图 → 转 base64 → 打 8091 → 把 image_url 换成 text。"""
    done = 0
    for m in (obj.get("messages") or []):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        newc = []
        for p in c:
            url = _img_url_of(p)
            if not url:
                newc.append(p)
                continue
            if not url.startswith("data:"):
                url = _file_or_http_to_b64(url)
            txt = _ocr_one(url)
            if txt:
                done += 1
                newc.append({"type": "text", "text": _ocr_text_block(txt)})
                log("OCR 成功，%d 字" % len(txt))
            else:
                newc.append({"type": "text", "text": "【图片（OCR 失败）】"})
        m["content"] = newc
        imgs = m.pop("images", None)
        if isinstance(imgs, list) and imgs:
            for u in imgs:
                if isinstance(u, dict):
                    u = u.get("url") or u.get("data") or ""
                if not u:
                    continue
                if not u.startswith("data:"):
                    u = _file_or_http_to_b64(u)
                txt = _ocr_one(u)
                if txt:
                    done += 1
                    m["content"].append({"type": "text", "text": _ocr_text_block(txt)})
    return done


def _has_image(payload):
    for m in payload.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if _img_url_of(p):
                    return True
        if isinstance(m.get("images"), list) and m.get("images"):
            return True
    return False


# ---------- ZhouRuler 辅助 ----------

def _last_user_text(payload):
    """取最后一条 user 消息的纯文本（列表形式就拼起来）。

    OCR 包装的那段要单独排除，规则要看的是「用户原话」，
    否则 OCR 出来的试卷文字会把「读一下」「求…的值」这些都带进来。
    """
    for m in reversed(payload.get("messages") or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text":
                    t = p.get("text") or ""
                    if not t.startswith("图片里的文字如下："):
                        parts.append(t)
            return "\n".join(parts).strip()
    return ""


def _ocr_text_of(payload):
    """把 OCR 生成的「图片里的文字如下」那几段拼出来，供规则判断识图质量。"""
    buf = []
    for m in (payload.get("messages") or []):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for p in c:
            if isinstance(p, dict) and p.get("type") == "text":
                t = p.get("text") or ""
                if t.startswith("图片里的文字如下："):
                    body = t.split("---")
                    buf.append(body[1] if len(body) > 1 else t)
    return "\n".join(buf)


CHERRY_DB = os.environ.get(
    "CHERRY_DB",
    r"C:\Users\HP\AppData\Roaming\CherryStudio\Data\cherrystudio.sqlite")
CHERRY_DB_AGE = int(os.environ.get("CHERRY_DB_AGE", "180"))
CHERRY_FILES = os.environ.get(
    "CHERRY_FILES",
    r"C:\Users\HP\AppData\Roaming\CherryStudio\Data\Files")


def _images_from_cherry_db(max_age=120):
    """Cherry 发请求时会把附件丢掉（实测 content 只剩纯文本 194 字符）。

    它自己库里存着两层线索，两条路都试：
      1. agent_session_message_file_ref（role='attachment'）→ file_entry(id, ext)
         文件在 <CHERRY_FILES>/<id>.<ext>
      2. agent_session_message.data 的 parts 里 type='file' 的 url
    按 rowid 倒序取最近的，只看 max_age 秒内的，避免抓历史图。
    """
    if not os.path.exists(CHERRY_DB):
        return []
    tmp = os.path.join(tempfile.gettempdir(), "_cherry_ro.sqlite")
    refs, parts_rows = [], []
    try:
        shutil.copy2(CHERRY_DB, tmp)
        for suffix in ("-wal", "-shm"):
            src = CHERRY_DB + suffix
            if os.path.exists(src):
                shutil.copy2(src, tmp + suffix)
        con = sqlite3.connect(tmp)
        try:
            refs = con.execute(
                "select fe.id, fe.ext, r.created_at "
                "from agent_session_message_file_ref r "
                "join file_entry fe on fe.id = r.file_entry_id "
                "where r.role = 'attachment' "
                "order by r.rowid desc limit 6").fetchall()
            parts_rows = con.execute(
                "select data from agent_session_message "
                "where role = 'user' order by rowid desc limit 6").fetchall()
        finally:
            con.close()
    except Exception as e:
        log("读 Cherry 库兜底失败：%r" % (e,))
        return []
    finally:
        for p in (tmp, tmp + "-wal", tmp + "-shm"):
            try:
                os.remove(p)
            except Exception:
                pass

    now_ms = time.time() * 1000.0

    # 路 1：file_ref → file_entry → Data/Files/<id>.<ext>
    for fid, ext, ts in refs:
        try:
            if ts and now_ms - float(ts) > max_age * 1000:
                continue
        except Exception:
            pass
        if not (ext or "").lower() in ("jpg", "jpeg", "png", "webp", "bmp", "gif"):
            continue
        path = os.path.join(CHERRY_FILES, "%s.%s" % (fid, ext))
        if os.path.exists(path):
            log("Cherry 没发图，从 file_ref 兜底捞到 %s（%.0f 秒前）" % (os.path.basename(path), (now_ms - float(ts or now_ms)) / 1000.0))
            return ["file:///" + path.replace("\\", "/")]

    # 路 2：消息 parts 里的 file url
    for (data,) in parts_rows:
        try:
            d = json.loads(data or "{}")
        except Exception:
            continue
        for p in (d.get("parts") or []):
            u = _img_url_of(p)
            if u:
                log("Cherry 没发图，从消息 parts 兜底捞到 %s" % u[-60:])
                return [u]
    return []


def start_child():
    global _proc
    if not EXE:
        raise RuntimeError("找不到 llama-diffusion-cli.exe，设 PANGU_EXE")
    if not MODEL:
        raise RuntimeError("找不到 pangu-diffusion-q4km.gguf，设 PANGU_MODEL")

    unload_other()

    # TEMP=0 是贪心解码，块扩散在贪心下一旦进入重复就永远出不来
    # （实测：整段变成「但k的值未给出，可能需要用户输入」无限循环）。
    # 给一点采样噪声就能跳出去。
    _temp = os.environ.get("DIFFUSION_TEMP", "0.3")
    # confidence 0.9 每步只揭一个大把握的位置，配合小温度不容易崩；
    # 想更快可以把 DIFFUSION_CONF 调低，但质量会掉。
    _conf = os.environ.get("DIFFUSION_CONF", "0.85")
    args = [EXE, "-m", MODEL, "-c", CTX, "-b", "16384", "-p", "x",
            "--diffusion-block-length", "32", "--diffusion-small-block", "8",
            "--diffusion-confidence-threshold", _conf,
            "-ngl", "99", "--temp", _temp, "-ctk", "q8_0", "-ctv", "q8_0",
            "--diffusion-http", str(CHILD_PORT)]
    env = dict(os.environ)
    env["DIFFUSION_IDLE_SECONDS"] = IDLE
    env["PANGU_UNLOAD_URL"] = ""  # 守护器已经代为卸载，别让子进程再调一遍
    _logdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projects",
                           "PanguDual-miOCRvision-llama", "logs")
    if not os.path.isdir(_logdir):
        _logdir = os.path.dirname(os.path.abspath(__file__))
    # 先清场：上一次的 CLI 可能还在（它自己要等 IDLE 秒才退），
    # 不清掉就会两个进程抢 8093，新的 bind 失败静默退出，
    # 请求全部落到旧进程上——表现就是「改了代码没生效、日志停在旧的一行」。
    _kill_all_children()

    _child_log = open(os.path.join(_logdir, "diffusion-child.log"), "ab", 0)
    _child_log.write(("\n===== spawn %s =====\n" % time.strftime("%Y-%m-%d %H:%M:%S")).encode())
    # CREATE_NO_WINDOW：否则每次拉起 CLI 都会弹一个黑框
    _flags = 0x08000000 if os.name == "nt" else 0
    _proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=_child_log,
                             env=env, creationflags=_flags)
    log("子进程 PID %d 启动中…" % _proc.pid)

    t0 = time.time()
    while time.time() - t0 < 180:
        if child_alive(3.0):
            log("子进程就绪，用时 %.1f 秒" % (time.time() - t0))
            return
        if _proc.poll() is not None:
            raise RuntimeError("子进程刚启动就退出了（退出码 %s）" % _proc.returncode)
        time.sleep(0.5)
    raise RuntimeError("子进程 180 秒没就绪")


def _kill_all_children():
    """杀掉所有 llama-diffusion-cli.exe（含上次残留的）。"""
    if os.name != "nt":
        return
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq llama-diffusion-cli.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=15,
                             creationflags=0x08000000).stdout
    except Exception as e:
        log("清场失败（tasklist）：%s" % e)
        return
    killed = []
    for line in (out or "").splitlines():
        parts = [x.strip('"') for x in line.split('","')]
        if len(parts) >= 2 and parts[0].lower().startswith("llama-diffusion-cli"):
            pid = parts[1].strip('"')
            if pid.isdigit():
                subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True,
                               timeout=15, creationflags=0x08000000)
                killed.append(pid)
    if killed:
        log("清场：杀掉残留 CLI %s" % ",".join(killed))
        time.sleep(2.0)


def ensure_child():
    with _lock:
        if child_alive():
            _last[0] = time.time()
            return
        log("子进程没在跑，拉起")
        start_child()
        _last[0] = time.time()


# ---------------------------------------------------------------- 转发
def forward(method, path, body, timeout=1800):
    conn = http.client.HTTPConnection(HOST, CHILD_PORT, timeout=timeout)
    headers = {"Content-Type": "application/json", "Connection": "close"} if body else {"Connection": "close"}
    try:
        conn.request(method, path, body=body, headers=headers)
        return conn.getresponse(), conn
    except Exception:
        conn.close()
        raise


class Handler(BaseHTTPRequestHandler):
    # ---- 最外层钩子：不管走哪个方法，先把原始请求记下来 ----
    # （之前的 log() 调在 do_POST 第一行都不打出，说明有东西在更早的地方就断了，
    #   所以改到协议层抓，一次到位。）
    def parse_request(self):
        ok = BaseHTTPRequestHandler.parse_request(self)
        try:
            _n = int(self.headers.get("Content-Length") or 0)
            _raw = self.rfile.read(_n) if _n and _n < 50_000_000 else b""
            if _raw:
                try:
                    _j = json.loads(_raw.decode("utf-8", "replace"))
                    _info = {"keys": list(_j.keys()), "msgs": []}
                    for _m in (_j.get("messages") or []):
                        _mc = _m.get("content")
                        if isinstance(_mc, list):
                            _info["msgs"].append({
                                "role": _m.get("role"),
                                "content": [{"type": (_x or {}).get("type"),
                                             "keys": list((_x or {}).keys()),
                                             "img_url_head": str((((_x or {}).get("image_url") or {}).get("url")
                                                                   if isinstance((_x or {}).get("image_url"), dict)
                                                                   else (_x or {}).get("image_url")) or "")[:60]}
                                            for _x in _mc],
                            })
                        else:
                            _info["msgs"].append({"role": _m.get("role"),
                                                  "content_type": type(_mc).__name__,
                                                  "len": len(str(_mc or ""))})
                    _info["other_msg_keys"] = sorted({k for _m in (_j.get("messages") or []) for k in _m.keys()})
                    _info["stream"] = _j.get("stream")
                    _info["model"] = _j.get("model")
                    _info["tools_n"] = len(_j.get("tools") or [])
                    open(r"D:\localAI\req-dump.json", "w", encoding="utf-8").write(
                        json.dumps(_info, ensure_ascii=False, indent=2))
                    log("抓包 %s %s：%d msgs, %s" % (self.command, self.path, len(_info["msgs"]),
                                                     "有图" if any(m.get("content") for m in _info["msgs"]) else "无图"))
                except Exception as _e:
                    log("抓包解析失败：%s" % _e)
                # 把 body 塞回去给 do_POST 用
                self.rfile = io.BytesIO(_raw)
        except Exception as _e:
            log("抓包最外层失败：%s" % _e)
        return ok

    protocol_version = "HTTP/1.1"
    server_version = "pangu-daemon/1.0"

    def log_message(self, fmt, *args):
        pass

    def handle_one_request(self):
        # Cherry 的端口探测会直接断开连接，默认实现会往 stderr 打一坨 traceback
        try:
            super().handle_one_request()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _err(self, code, msg):
        self._send(code, json.dumps({"error": {"message": msg, "type": "daemon_error"}},
                                    ensure_ascii=False).encode("utf-8"))

    # ---------------- GET
    def do_GET(self):
        if self.path in ("/health", "/"):
            self._send(200, json.dumps({"status": "ok", "child": child_alive(),
                                        "port": DAEMON_PORT, "child_port": CHILD_PORT}).encode())
            return
        if self.path == "/v1/unload":
            with _lock:
                if _busy[0] > 0:
                    self._send(200, json.dumps({"ok": False, "busy": True}).encode())
                    return
                try:
                    if _proc and _proc.poll() is None:
                        _proc.terminate()
                except Exception:
                    pass
            self._send(200, json.dumps({"ok": True}).encode())
            return
        if self.path == "/v1/models":
            if not child_alive():
                # 没起也报一个，Cherry 的「检测」才不会红
                self._send(200, json.dumps({
                    "object": "list",
                    "data": [{"id": "pangu-diffusion-7b", "object": "model", "owned_by": "pangu"}],
                }).encode())
                return
            try:
                r, conn = forward("GET", self.path)
                data = r.read()
                conn.close()
                self._send(r.status, data)
            except Exception as e:
                self._err(503, "子进程无响应：%s" % e)
            return
        self._err(404, "not found")

    # ---------------- POST
    def do_POST(self):
        log("POST %s 收到（%s 字节）" % (self.path, self.headers.get("Content-Length")))
        if self.path != "/v1/chat/completions":
            self._err(404, "not found")
            return

        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b"{}"
            req = json.loads(body.decode("utf-8", "replace"))
        except Exception as e:
            self._err(400, "请求体解析失败：%s" % e)
            return

        _norm_images(req)

        try:
            # 调试：看 Cherry 怎么传图
            _dump = {"keys": list(req.keys()), "msgs": []}
            for _m in (req.get("messages") or []):
                _mm = {"role": _m.get("role")}
                _c = _m.get("content")
                if isinstance(_c, list):
                    _mm["content"] = [{"type": (_p or {}).get("type"),
                                       "keys": list((_p or {}).keys()),
                                       "url_head": str(((_p or {}).get("image_url") or {}).get("url", ""))[:40]}
                                      for _p in _c]
                else:
                    # 字符串形态也要看内容 —— Cherry 可能把图转成文字或直接丢掉
                    _s = str(_c or "")
                    _mm["content"] = _s if len(_s) <= 3000 else (_s[:3000] + "…[共 %d chars]" % len(_s))
                _dump["msgs"].append(_mm)
            open(r"D:\localAI\req-dump.json", "w", encoding="utf-8").write(
                json.dumps(_dump, ensure_ascii=False, indent=2))
        except Exception:
            pass
        want_stream = bool(req.get("stream"))
        has_img = _has_image(req)

        # Cherry 2.2.5 在 Agent 模式下发请求时会把附件丢掉（content 只剩纯文本），
        # 但它自己库里存着完整的 file part，这里兜底捞回来。
        if not has_img:
            _fb = _images_from_cherry_db(max_age=CHERRY_DB_AGE)
            if _fb:
                for _m in reversed(req.get("messages") or []):
                    if _m.get("role") != "user":
                        continue
                    _c = _m.get("content")
                    if isinstance(_c, list):
                        _c.append({"type": "file", "mediaType": "image/jpeg", "url": _fb[0]})
                    else:
                        _m["content"] = [
                            {"type": "text", "text": str(_c or "")},
                            {"type": "file", "mediaType": "image/jpeg", "url": _fb[0]},
                        ]
                    break
                _norm_images(req)
                has_img = _has_image(req)

        # ---- ZhouRuler：能自己干的事，别让模型去辩论 ----
        # 命中 CF >= 0.6 的规则就自己处理（读文件 / 搜索 / 反问 / 算术），
        # 模型根本不参与；没命中才往下走。
        _wm = None
        try:
            _eng = zhou_ruler.get_engine(log=log)
            _wm = zhou_ruler.WorkingMemory(
                text=_last_user_text(req),
                ocr_text=_ocr_text_of(req),
                has_image=has_img,
                n_tools=len(req.get("tools") or []))
            _res = _eng.infer(_wm)
            if _res:
                _kind, _val = _res
                if _kind == "reply":
                    _txt = _val or ""
                    log("ZhouRuler 直答（%s）→ %s" % (",".join(_wm.fired), _txt[:60]))
                    if want_stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        def _ev(obj):
                            self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n")
                                             .encode("utf-8"))
                            self.wfile.flush()
                        _ev({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                        _ev({"choices": [{"index": 0, "delta": {"content": _txt}}]})
                        _ev({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        self._send(200, json.dumps({
                            "id": "zhou-ruler", "object": "chat.completion",
                            "model": req.get("model") or "pangu-diffusion-7b",
                            "choices": [{"index": 0, "message": {"role": "assistant",
                                                                  "content": _txt},
                                         "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                                      "total_tokens": 0}}, ensure_ascii=False).encode("utf-8"))
                    return
                if _kind == "prompt" and _val:
                    for _m in reversed(req.get("messages") or []):
                        if _m.get("role") == "user":
                            _m["content"] = _val
                            break
                    body = json.dumps(req, ensure_ascii=False).encode("utf-8")
                    log("ZhouRuler 改写 prompt（%s）" % ",".join(_wm.fired))
        except Exception as e:
            log("ZhouRuler 出错：%s" % e)

        # ---- 流式：0 秒先把响应头和 role chunk 发出去，再去冷启动 / 调模型 ----
        # 否则 Cherry 要干等 6 秒冷启动 + 30 秒推理才见到第一个字节，
        # 直接判「返回内容格式无效」。
        if want_stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            wlock = threading.Lock()

            def sse(obj):
                self.wfile.write(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            _mid = req.get("model", "pangu-diffusion-7b")

            def chunk(content="", role=None, finish=None):
                d = {}
                if role:
                    d["role"] = role
                if content:
                    d["content"] = content
                with wlock:
                    sse({"id": "chatcmpl-pangu", "object": "chat.completion.chunk", "model": _mid,
                         "choices": [{"index": 0, "delta": d, "finish_reason": finish}]})

            chunk(role="assistant")

            stop_hb = threading.Event()

            def heartbeat():
                while not stop_hb.wait(8.0):
                    try:
                        chunk()
                    except Exception:
                        break

            threading.Thread(target=heartbeat, daemon=True).start()

            try:
                if has_img:
                    try:
                        ensure_ocr()
                        n_ocr = _ocr_messages(req)
                        if n_ocr:
                            body = json.dumps(req, ensure_ascii=False).encode("utf-8")
                            log("守护器已 OCR %d 张图，改发文字版" % n_ocr)
                    except Exception as e:
                        log("OCR 失败，图片会变成占位文字：%s" % e)
                try:
                    ensure_child()
                except Exception as e:
                    log("拉起失败：%s" % e)
                    chunk(content="[错误] %s" % e)
                    chunk(finish="stop")
                    with wlock:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    return

                _busy[0] += 1
                r, conn = forward("POST", self.path, body)
                ctype = r.getheader("Content-Type", "application/json")
                if "text/event-stream" in ctype:
                    # 流式：先把 content 全收下来，收完统一走 ZhouRuler 清洗再一次性发。
                    #
                    # 为什么要缓冲？原来这里是 `self.wfile.write(data)` 原样转发，
                    # 结果模型退化成「，，，，，，，，」时那串垃圾直接漏到 Cherry 上，
                    # 而 _postprocess（含 cut_terminal_repeat 规则）只有非流式分支才调。
                    # 块扩散本来就是一次出一整块 32 token，逐 token 转发也没多少实时感，
                    # 换来的是「输出不会满屏逗号」。
                    acc = []
                    for line in r:
                        s = line.decode("utf-8", "replace")
                        if not s.startswith("data: "):
                            continue
                        payload = s[6:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            d = json.loads(payload)
                        except Exception:
                            continue
                        for ch in (d.get("choices") or []):
                            piece = (ch.get("delta") or {}).get("content") or ""
                            if piece:
                                acc.append(piece)
                    conn.close()
                    raw = "".join(acc)
                    txt = _postprocess(raw) if raw else ""
                    if raw and len(txt) != len(raw):
                        log("流式输出清洗：%d → %d 字" % (len(raw), len(txt)))
                    chunk(content=txt)
                    chunk(finish="stop")
                    with wlock:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    return
                else:
                    d = json.loads(r.read().decode("utf-8", "replace"))
                    conn.close()
                    txt = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
                    txt = _postprocess(txt)
                    chunk(content=txt)
                    chunk(finish="stop")
                    with wlock:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    return
            except Exception as e:
                log("流式转发失败：%s" % e)
                try:
                    chunk(content="[错误] %s" % e)
                    chunk(finish="stop")
                    with wlock:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                except Exception:
                    pass
            else:
                conn.close()
            finally:
                stop_hb.set()
                _busy[0] -= 1
                _last[0] = time.time()
            return

        # ---- 非流式 ----
        if has_img:
            try:
                ensure_ocr()
                n_ocr = _ocr_messages(req)
                if n_ocr:
                    body = json.dumps(req, ensure_ascii=False).encode("utf-8")
                    log("守护器已 OCR %d 张图，改发文字版" % n_ocr)
            except Exception as e:
                log("OCR 失败：%s" % e)
        try:
            ensure_child()
        except Exception as e:
            log("拉起失败：%s" % e)
            self._err(503, "%s" % e)
            return

        _busy[0] += 1
        try:
            r, conn = forward("POST", self.path, body)
            data = r.read()
            conn.close()
            # 非流式也要过一遍输出清洗，否则复读（一屏逗号）会原样透给 Cherry
            try:
                _d = json.loads(data.decode("utf-8", "replace"))
                _ch = (_d.get("choices") or [{}])[0]
                _msg = _ch.get("message") or {}
                if isinstance(_msg.get("content"), str):
                    _msg["content"] = _postprocess(_msg["content"])
                    _ch["message"] = _msg
                    data = json.dumps(_d, ensure_ascii=False).encode("utf-8")
            except Exception as _e2:
                log("输出清洗跳过：%s" % _e2)
            self._send(r.status, data, r.getheader("Content-Type", "application/json"))
        except Exception as e:
            log("转发失败：%s" % e)
            try:
                self._err(503, "转发失败：%s" % e)
            except Exception:
                pass
        finally:
            _busy[0] -= 1
            _last[0] = time.time()


def main():
    if not EXE:
        log("❌ 找不到 llama-diffusion-cli.exe")
        log("   设 PANGU_EXE 环境变量，或把它放到 src/llama.cpp/build-vulkan/bin/")
        sys.exit(1)
    if not MODEL:
        log("❌ 找不到 pangu-diffusion-q4km.gguf")
        log("   设 PANGU_MODEL 环境变量")
        sys.exit(1)

    log("exe   = %s" % EXE)
    log("model = %s" % MODEL)

    class _Srv(ThreadingHTTPServer):
        allow_reuse_address = False   # 关键：不许端口复用。
        # 否则旧进程没死透时新进程也能 bind 成功，两个一起抢请求，
        # 表现就是「日志时有时无、改了不生效」（这个坑踩了两次）。

    try:
        srv = _Srv((HOST, DAEMON_PORT), Handler)
    except OSError as e:
        log("❌ 绑定 %s:%d 失败：%r" % (HOST, DAEMON_PORT, e))
        log("   说明还有旧守护器占着端口，先杀掉再启动：")
        log("   Get-CimInstance Win32_Process -Filter \"Name='pythonw.exe' OR Name='python.exe'\" | Where-Object { $_.CommandLine -like '*diffusion_daemon*' }")
        sys.exit(2)
    log("监听 %s:%d → 子进程 %d，空闲 %s 秒退出" % (HOST, DAEMON_PORT, CHILD_PORT, IDLE))
    log("子进程%s" % ("已在跑" if child_alive() else "未启动（首个请求时拉起）"))
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if _proc and _proc.poll() is None:
            _proc.terminate()
        srv.server_close()


if __name__ == "__main__":
    main()
