#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 pangu-diffusion-llamacpp.patch 应用到 llama.cpp 源码。

为什么自己写 applier 而不用 git apply：
    本机没有 git。这个 applier 支持模糊定位（在 ±200 行范围内找锚点），
    对付上游小改动更稳。

用法:
    python apply_patch.py --source src/llama.cpp --patch patch/pangu-diffusion-llamacpp.patch
"""

import argparse
import os
import re
import sys

# Windows 的 CI runner 默认 stdout 是 cp1252，中文 print 会抛 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


CONTEXT_WINDOW = 200


def parse_hunks(patch_text):
    """解析 unified diff → [(file, [(old_start, old_lines, new_lines), ...])]"""
    files = []
    cur_file = None
    cur_hunks = []
    lines = patch_text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("diff --git"):
            if cur_file and cur_hunks:
                files.append((cur_file, cur_hunks))
            cur_file = None
            cur_hunks = []
            i += 1
            continue
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            i += 1
            continue
        if ln.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln)
            if not m:
                i += 1
                continue
            old_start = int(m.group(1))
            old_count = int(m.group(2) or "1")
            body = []
            i += 1
            while i < len(lines):
                b = lines[i]
                if b.startswith("@@ ") or b.startswith("diff --git"):
                    break
                if b.startswith("--- ") or b.startswith("+++ "):
                    break
                body.append(b)
                i += 1
            cur_hunks.append((old_start, old_count, body))
            continue
        i += 1
    if cur_file and cur_hunks:
        files.append((cur_file, cur_hunks))
    return files


def split_hunk(body):
    """拆成 (context_before, removed, added, context_after)"""
    removed, added = [], []
    ctx_before, ctx_after = [], []
    for ln in body:
        if ln.startswith("-") and not ln.startswith("---"):
            removed.append(ln[1:])
        elif ln.startswith("+") and not ln.startswith("+++"):
            added.append(ln[1:])
        elif ln.startswith(" "):
            if not added and not removed:
                ctx_before.append(ln[1:])
            else:
                ctx_after.append(ln[1:])
        elif ln in ("\\ No newline at end of file\n", "\\ No newline at end of file"):
            continue
    return ctx_before, removed, added, ctx_after


def find_block(lines, block, hint, window=CONTEXT_WINDOW):
    """在 hint 附近找 block 起始行，返回行号或 None"""
    n = len(block)
    if n == 0:
        return None
    lo = max(0, hint - window)
    hi = min(len(lines), hint + window)
    for i in range(lo, hi - n + 1):
        if all(lines[i + j] == block[j] for j in range(n)):
            return i
    # 全文兜底
    for i in range(0, len(lines) - n + 1):
        if all(lines[i + j] == block[j] for j in range(n)):
            return i
    return None


def apply_file(root, rel, hunks, dry=False):
    path = os.path.join(root, rel.replace("/", os.sep))
    if not os.path.isfile(path):
        return "缺少文件 " + rel
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"

    applied = 0
    for idx, (old_start, old_count, body) in enumerate(hunks, 1):
        ctx_before, removed, added, ctx_after = split_hunk(body)
        if not removed and not added:
            continue

        # 纯新增（removed 为空）：锚在 ctx_before 之后
        if not removed:
            if ctx_before:
                pos = find_block(lines, ctx_before, old_start - 1)
                if pos is None:
                    return "hunk#%d 找不到上下文（%s）" % (idx, rel)
                ins = pos + len(ctx_before)
            else:
                ins = max(0, old_start - 1)
            lines[ins:ins] = [a if a.endswith("\n") else a + "\n" for a in added]
            applied += 1
            continue

        # 替换：定位 removed 块
        pos = find_block(lines, removed, old_start - 1)
        if pos is None:
            return "hunk#%d 找不到被替换的 %d 行（%s）" % (idx, len(removed), rel)
        new = [a if a.endswith("\n") else a + "\n" for a in added]
        lines[pos:pos + len(removed)] = new
        applied += 1

    if not dry:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("".join(lines))
    return "OK 应用 %d/%d hunk" % (applied, len(hunks))


# 这些文件不打补丁，直接用 patch/ 里的完整版覆盖。
# 原因：本地对 diffusion-cli.cpp 的改动（--diffusion-server 常驻模式、长度修正、
# out 数组修复）已经远超原补丁的上下文行，unified diff 对不上了。
OVERRIDES = {
    "examples/diffusion/diffusion-cli.cpp": "local-diffusion-cli.cpp",
    "examples/diffusion/diffusion.cpp": "upstream-diffusion.cpp",
    "examples/diffusion/diffusion.h": "upstream-diffusion.h",
}


def apply_overrides(source, patch_dir="patch"):
    """把 patch/ 里的完整文件复制到源码树对应位置。返回 [(rel, ok, msg)]。"""
    out = []
    for rel, fname in OVERRIDES.items():
        src = os.path.join(patch_dir, fname)
        dst = os.path.join(source, rel.replace("/", os.sep))
        if not os.path.isfile(src):
            out.append((rel, False, "找不到 %s" % src))
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            fo.write(fi.read())
        out.append((rel, True, "用 %s 覆盖（%d 字节）" % (fname, os.path.getsize(src))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="src/llama.cpp")
    ap.add_argument("--patch", default="patch/pangu-diffusion-llamacpp.patch")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    if not os.path.isdir(a.source):
        print("❌ 源码目录不存在: %s" % a.source)
        sys.exit(1)
    with open(a.patch, "r", encoding="utf-8") as f:
        patch_text = f.read()

    files = parse_hunks(patch_text)
    print("补丁包含 %d 个文件\n" % len(files))

    bad = 0
    for rel, hunks in files:
        if rel in OVERRIDES:
            print("⏭ %-46s 跳过补丁，稍后用完整文件覆盖" % rel)
            continue
        res = apply_file(a.source, rel, hunks, a.dry)
        mark = "✅" if res.startswith("OK") else "❌"
        print("%s %-46s %s" % (mark, rel, res))
        if not res.startswith("OK"):
            bad += 1

    if not a.dry and OVERRIDES:
        print()
        for _rel, _ok, _msg in apply_overrides(a.source):
            print("%s %-46s %s" % ("✅" if _ok else "❌", _rel, _msg))
            if not _ok:
                bad += 1

    if bad:
        print("\n⚠ %d 个文件失败。若是 diffusion.cpp，需要手工补这两处：" % bad)
        print("   1) get_num_transfer_tokens 后多了重复的 'return num_transfer_tokens; }'")
        print("   2) diffusion_generate 的签名被拆成两半（缺 n_input / params / 函数体）")
        print("   参考 patch/upstream-diffusion.cpp（已打过补丁的完整文件）")
        sys.exit(1)
    print("\n全部成功")


if __name__ == "__main__":
    main()
