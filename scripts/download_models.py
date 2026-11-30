#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载 PanguDual 需要的三个模型文件。

走 ModelScope（实测 23 MB/s），不走 hf-mirror（0.16 MB/s，会限速）。

用法:
    python download_models.py                 # 下全部
    python download_models.py --dir D:\\models  # 指定目录
    python download_models.py --mirror hf     # 换回 hf-mirror
"""

import argparse
import os
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Windows 的 CI runner 默认 stdout 是 cp1252，中文 print 会抛 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

# (显示名, 仓库, 文件名, 预期字节数)
FILES = [
    ("盘古 Q4_K_M", "HelloSun/openPangu-R-7B-Diffusion-Q4KM",
     "pangu-diffusion-Q4_K_M.gguf", 4_590_000_000),
    ("OCR 主模型", "prithivMLmods/Xiaomi-OCR-0-GGUF",
     "Xiaomi-OCR-0.Q4_K_M.gguf", 529_000_000),
    ("OCR 视觉编码器", "prithivMLmods/Xiaomi-OCR-0-GGUF",
     "Xiaomi-OCR-0.mmproj-bf16.gguf", 207_000_000),
]

MODELSCOPE = "https://modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={fn}"
HFMIRROR = "https://hf-mirror.com/{repo}/resolve/main/{fn}"

CHUNK = 2 * 1024 * 1024
WORKERS = 24


def head_size(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
        return int(r.headers["Content-Length"])


def fetch(url, start, end, retries=6):
    for i in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0",
                              "Range": "bytes=%d-%d" % (start, end)})
            with urllib.request.urlopen(req, timeout=120, context=CTX) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(1.0 * (i + 1))


def download(url, out, name):
    total = head_size(url)
    if os.path.exists(out) and os.path.getsize(out) == total:
        print("  跳过（已完整 %.1f MB）" % (total / 2**20))
        return
    ranges = [(i, min(i + CHUNK - 1, total - 1)) for i in range(0, total, CHUNK)]
    t0 = time.time()
    buf = {}
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch, url, s, e): (s, e) for s, e in ranges}
        for f in futs:
            s, e = futs[f]
            buf[s] = f.result()
            done += 1
            if done % 40 == 0 or done == len(ranges):
                mb = sum(len(v) for v in buf.values()) / 2**20
                print("  %s %d/%d  %.1f/%.1f MB  %.2f MB/s" % (
                    name, done, len(ranges), mb, total / 2**20,
                    mb / max(time.time() - t0, 0.01)), flush=True)
    tmp = out + ".part"
    with open(tmp, "wb") as fh:
        for s in sorted(buf):
            fh.write(buf[s])
    os.replace(tmp, out)
    print("  完成 %.1f MB，用时 %.0f 秒" % (os.path.getsize(out) / 2**20, time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "models", "gguf"))
    ap.add_argument("--mirror", choices=["modelscope", "hf"], default="modelscope")
    a = ap.parse_args()

    os.makedirs(a.dir, exist_ok=True)
    print("目标目录: %s" % a.dir)
    print("镜像: %s\n" % a.mirror)
    for name, repo, fn, _ in FILES:
        out = os.path.join(a.dir, fn)
        print("[%s] %s" % (name, fn))
        tpl = MODELSCOPE if a.mirror == "modelscope" else HFMIRROR
        url = tpl.format(repo=repo, fn=fn)
        try:
            download(url, out, name)
        except Exception as e:
            print("  ❌ 失败: %s" % e)
            print("     可手动下载: %s" % url)
    print("\n全部完成。校验：python ../server/pangu_vision.py --check")


if __name__ == "__main__":
    main()
