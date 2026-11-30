#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按 b11719 的 tree 清单从 jsDelivr 拉 llama.cpp 源码。

为什么不用 git clone：
    本机没有 git，而且 codeload.github.com / github.com/archive 在国内极慢甚至卡死。
    实测 10 个镜像里只有 jsDelivr 的两个子域可用（gcore / fastly）。
    cdn.jsdelivr.net 与 data.jsdelivr.com 被墙（10054 / 403）。

用法:
    python fetch_source.py --tag b11719 --out src/llama.cpp
"""

import argparse
import json
import os
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

# Windows 的 CI runner 默认 stdout 是 cp1252，中文 print 会抛 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

API = "https://api.github.com"
CDNS = [
    "https://gcore.jsdelivr.net/gh/ggml-org/llama.cpp@",
    "https://fastly.jsdelivr.net/gh/ggml-org/llama.cpp@",
]

# 这些目录/扩展不需要（示例工程里的移动端、脚本）
SKIP = (
    "examples/llama.android/", "examples/llama.swiftui/", "examples/sycl/",
    "examples/model-conversion/scripts/", "tools/ui/", ".github/", ".devops/",
    "ggml/src/ggml-cuda/", "ggml/src/ggml-vulkan/", "ggml/src/ggml-opencl/",
    "ggml/src/ggml-hexagon/", "ggml/src/ggml-virtgpu/", "ggml/src/ggml-sycl/",
    "ggml/src/ggml-kompute/", "ggml/src/ggml-cann/", "ggml/src/ggml-rpc/",
)
SKIP_EXT = (".jar", ".sh", ".pyc")
# 但转换脚本要留（gguf-py 和 conversion 是 Python 工具链）
KEEP_PREFIX = ("gguf-py/", "conversion/", "cmake/", "grammars/", "licenses/", "vendor/")


def get(url, timeout=60, retries=3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as e:
            if i == retries - 1:
                raise
            time.sleep(1.0 * (i + 1))


def fetch_tree(tag):
    url = "%s/repos/ggml-org/llama.cpp/git/trees/%s?recursive=1" % (API, tag)
    print("拉取 tree: %s" % url)
    raw = get(url, timeout=180)
    data = json.loads(raw.decode("utf-8"))
    paths = [e["path"] for e in data.get("tree", []) if e.get("type") == "blob"]
    print("共 %d 个文件" % len(paths))
    return paths


def wanted(p):
    if p.startswith(KEEP_PREFIX):
        return True
    if any(p.startswith(s) for s in SKIP):
        return False
    if p.lower().endswith(SKIP_EXT):
        return False
    return True


def fetch_one(tag, out, path):
    dst = os.path.join(out, path.replace("/", os.sep))
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return path, "skip", 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    last = None
    for cdn in CDNS:
        for attempt in range(2):
            try:
                data = get(cdn + tag + "/" + path, timeout=45, retries=1)
                with open(dst, "wb") as f:
                    f.write(data)
                return path, "ok", len(data)
            except Exception as e:
                last = e
    return path, "fail: %s" % str(last)[:80], 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="b11719")
    ap.add_argument("--out", default="src/llama.cpp")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    paths = [p for p in fetch_tree(a.tag) if wanted(p)]
    print("需要 %d 个文件 → %s\n" % (len(paths), out))

    ok = fail = skip = 0
    total = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(fetch_one, a.tag, out, p) for p in paths]
        for i, fut in enumerate(as_completed(futs), 1):
            p, st, n = fut.result()
            if st == "ok":
                ok += 1
                total += n
            elif st == "skip":
                skip += 1
            else:
                fail += 1
                print("  ❌ %s" % p)
            if i % 100 == 0:
                print("  %d/%d  成功 %d  跳过 %d  失败 %d" % (i, len(paths), ok, skip, fail))

    print("\n完成：成功 %d / 跳过 %d / 失败 %d，%.1f MB，%.0f 秒"
          % (ok, skip, fail, total / 2**20, time.time() - t0))

    # 检查关键文件
    need = [
        "CMakeLists.txt", "src/llama-arch.cpp", "src/llama-model.h",
        "src/llama-memory.h", "common/arg.cpp", "common/common.h",
        "examples/diffusion/diffusion.cpp", "examples/diffusion/diffusion.h",
        "examples/diffusion/diffusion-cli.cpp",
    ]
    print("\n关键文件检查：")
    missing = []
    for n in need:
        f = os.path.join(out, n.replace("/", os.sep))
        if os.path.isfile(f):
            print("  ✅ %s" % n)
        else:
            print("  ❌ %s" % n)
            missing.append(n)
    if missing:
        print("\n⚠ 缺文件，重跑本脚本会补（已存在的会跳过）")
        sys.exit(1)


if __name__ == "__main__":
    main()
