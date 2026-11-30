#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""精简安装 CUDA Toolkit 13（只下编译必需的 5 个组件，415 MB）。

为什么存在：
    官方 installer 3+ GB，而编译 llama.cpp 只需要 nvcc + 头文件 + cuBLAS。
    这套脚本从 redistrib 清单里挑组件，绕过完整安装。

重要提醒：
    CUDA 13.0.48 的 cudafe++ 只支持到 MSVC 14.4x（VS 2022）。
    如果你装的是 VS 2026/18（MSVC 14.5x），编译 CUDA 时会崩：
        nvcc error : 'cudafe++' died with status 0xC0000005 (ACCESS_VIOLATION)
    -allow-unsupported-compiler 也救不了。要么装 VS 2022，要么改用 Vulkan 后端。

用法:
    python install_cuda_slim.py                  # 装到 D:\\localAI\\runtime\\cuda13
    python install_cuda_slim.py --dir D:\\cuda13
    python install_cuda_slim.py --check          # 只检查现有安装
"""

import argparse
import json
import os
import pathlib
import ssl
import sys
import time
import urllib.request
import zipfile

# Windows 的 CI runner 默认 stdout 是 cp1252，中文 print 会抛 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

REDIST_JSON = "https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.0.json"
BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"

# 编译 llama.cpp + cuBLAS 真正需要的组件
NEEDED = ["cuda_nvcc", "cuda_cudart", "cuda_crt", "cuda_cccl", "libcublas"]


def get(url, timeout=120, retries=4):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def install(dest):
    print("拉取组件清单: %s" % REDIST_JSON)
    manifest = json.loads(get(REDIST_JSON, timeout=60).decode("utf-8"))
    print("清单 %d 字节\n" % len(json.dumps(manifest)))

    os.makedirs(dest, exist_ok=True)
    total_bytes = 0
    for comp in NEEDED:
        entry = (manifest.get(comp) or {}).get("windows-x86_64")
        if not entry:
            print("  ⚠ %s 没有 windows-x86_64 条目，跳过" % comp)
            continue
        rel = entry.get("relative_path")
        size = entry.get("size")
        size_mb = (int(size) / 2**20) if size else 0
        if not rel:
            print("  ⚠ %s 缺 relative_path，跳过" % comp)
            continue
        url = BASE + rel
        print("[%s] %s  (%.1f MB)" % (comp, os.path.basename(rel), size_mb))
        t0 = time.time()
        data = get(url, timeout=600)
        print("  下载 %.1f MB，%.0f 秒" % (len(data) / 2**20, time.time() - t0))
        total_bytes += len(data)

        # zip 里套一层 <pkg>-windows-x86_64-<ver>-archive/，剥掉再合并
        import io
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            roots = {n.split("/")[0] for n in names if "/" in n}
            prefix = (roots.pop() + "/") if len(roots) == 1 else ""
            n = 0
            for info in z.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if prefix and name.startswith(prefix):
                    name = name[len(prefix):]
                if not name:
                    continue
                out = os.path.join(dest, name.replace("/", os.sep))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(info) as src, open(out, "wb") as dst:
                    dst.write(src.read())
                n += 1
            print("  解压 %d 个文件" % n)

    print("\n合计下载 %.1f MB" % (total_bytes / 2**20))
    check(dest)


def check(dest):
    nvcc = os.path.join(dest, "bin", "nvcc.exe")
    print("\n=== 校验 ===")
    print("目录: %s" % dest)
    if os.path.isfile(nvcc):
        print("nvcc: ✅ %s" % nvcc)
        try:
            import subprocess
            out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30)
            for line in (out.stdout or "").splitlines():
                if "release" in line or "Build" in line:
                    print("  " + line.strip())
        except Exception as e:
            print("  跑 --version 失败: %s" % e)
    else:
        print("nvcc: ❌ 不存在")
    hc = os.path.join(dest, "include", "crt", "host_config.h")
    print("crt/host_config.h: %s" % ("✅" if os.path.isfile(hc) else "❌（缺 cuda_crt 组件）"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(pathlib.Path(__file__).parent.parent / "runtime" / "cuda13"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        check(a.dir)
    else:
        install(a.dir)


if __name__ == "__main__":
    main()
