#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把项目一键推到 GitHub（不需要装 git）。

原理：用 GitHub REST API 逐个文件上传（base64），提交信息可以合成一次 commit。

用法:
    set GITHUB_TOKEN=ghp_xxx
    python publish_github.py --owner <你的用户名> --repo PanguDual-miOCRvision-llama

    # 想推到一个已有仓库，加 --update
    python publish_github.py --owner me --repo X --update

token 权限：repo（经典）或 Contents: Read and write（细粒度）。
"""

import argparse
import base64
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

# Windows 的 CI runner 默认 stdout 是 cp1252，中文 print 会抛 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


API = "https://api.github.com"
CTX = ssl.create_default_context()

SKIP_DIRS = {".git", "__pycache__", "build", "build-cpu", "build-vulkan", "models", "src", "node_modules",
             "logs", "workspace", ".venv", "venv"}
SKIP_EXT = {".exe", ".dll", ".gguf", ".lib", ".obj", ".zip", ".7z", ".pyc"}
SKIP_FILES = {".DS_Store", "Thumbs.db"}
# GitHub 要求 token 有 workflow scope 才能推 .github/workflows/，
# 没有的话 create-tree 会返回 404（不是 403，很迷惑）。默认跳过。
SKIP_PATHS = {".github/workflows/"}

DEFAULT_TOPICS = [
    "llama-cpp", "pangu", "diffusion-llm", "dllm", "vulkan",
    "gguf", "ocr", "local-llm", "windows", "cuda",
    "openai-compatible", "cherry-studio", "block-diffusion",
    "xiaomi-ocr", "ascend", "slm", "inference", "cpp",
]


def api(method, path, token, body=None, timeout=60):
    url = API + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    req.add_header("User-Agent", "PanguDual-publisher")
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw.decode("utf-8", "replace")}


def collect(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn in SKIP_FILES:
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext in SKIP_EXT:
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace("\\", "/")
            if any(rel.startswith(p) for p in SKIP_PATHS):
                continue
            with open(full, "rb") as f:
                out.append((rel, f.read()))
    out.sort()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True, help="GitHub 用户名或组织")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--update", action="store_true", help="仓库已存在，直接覆盖文件")
    ap.add_argument("--desc", default="")
    ap.add_argument("--message", default="", help="commit message（默认按仓库名自动生成）")
    ap.add_argument("--reset", action="store_true",
                    help="丢弃全部历史，创建孤立 commit 并强推（用于修正初始 commit message）")
    ap.add_argument("--topics", default=",".join(DEFAULT_TOPICS),
                    help="逗号分隔，最多 20 个，小写 + 连字符")
    ap.add_argument("--no-topics", action="store_true", help="不设置标签")
    a = ap.parse_args()

    if not a.desc:
        a.desc = "%s —— 由 publish_github.py 发布" % a.repo
    if not a.message:
        a.message = "feat: %s 初始版本" % a.repo

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        print("❌ 没找到 GITHUB_TOKEN 环境变量")
        print("   PowerShell: $env:GITHUB_TOKEN = 'ghp_xxx'")
        sys.exit(1)

    root = os.path.abspath(a.root)
    files = collect(root)
    print("收集到 %d 个文件" % len(files))

    # 1. 建仓库
    if not a.update:
        st, body = api("POST", "/user/repos", token, {
            "name": a.repo,
            "description": a.desc,
            "private": False,
            "auto_init": False,
            "has_issues": True,
            "has_wiki": False,
        })
        if st == 201:
            print("✅ 仓库已创建: %s" % body.get("html_url"))
        elif st == 422:
            print("ℹ 仓库已存在，改为更新模式")
        else:
            print("❌ 建仓库失败 %d: %s" % (st, body))
            sys.exit(1)
        time.sleep(2)

    # 2. 拿默认分支的最新 commit（作为后续每个文件提交的 parent）
    st, ref = api("GET", "/repos/%s/%s/git/ref/heads/%s" % (a.owner, a.repo, a.branch), token)
    parents = []
    if st == 200 and ref.get("object"):
        parents = [ref["object"]["sha"]]
        print("当前 HEAD: %s" % parents[0][:10])
    elif st in (404, 409):
        # 完全空的仓库：Git Data API 建 blob 会 409，必须先用 Contents API 播一个种子文件
        print("仓库为空，先用 Contents API 建一个种子 commit ...")
        seed = (
            "# %s\n\n" % a.repo
            + "> 初始化占位。完整内容会在下一次提交中覆盖。\n\n"
            + "如果看到这行并且下面的 commit 没有跟上，说明发布脚本在第一步之后失败了，"
            + "重新运行 `python scripts/publish_github.py --update` 即可。\n"
        )
        st2, b2 = api("PUT", "/repos/%s/%s/contents/README.md" % (a.owner, a.repo), token, {
            "message": "chore: init repository",
            "content": base64.b64encode(seed.encode("utf-8")).decode("ascii"),
        })
        if st2 not in (200, 201):
            print("❌ 播种失败 %d: %s" % (st2, b2))
            sys.exit(1)
        print("✅ 种子 commit: %s" % b2.get("commit", {}).get("sha", "?")[:10])
        time.sleep(1.5)
        st, ref = api("GET", "/repos/%s/%s/git/ref/heads/%s" % (a.owner, a.repo, a.branch), token)
        if st == 200 and ref.get("object"):
            parents = [ref["object"]["sha"]]
            print("当前 HEAD: %s" % parents[0][:10])
        else:
            print("⚠ 播种后仍读不到 HEAD %d: %s" % (st, ref))
    else:
        print("⚠ 读 HEAD 失败 %d: %s" % (st, ref))

    # 3. 建 blob
    print("\n上传 blob ...")
    tree = []
    failed = []
    for rel, data in files:
        st, body = api("POST", "/repos/%s/%s/git/blobs" % (a.owner, a.repo), token, {
            "content": base64.b64encode(data).decode("ascii"),
            "encoding": "base64",
        })
        if st == 201:
            tree.append({"path": rel, "mode": "100644", "type": "blob", "sha": body["sha"]})
            print("  ✅ %s (%d B)" % (rel, len(data)))
        else:
            failed.append(rel)
            print("  ❌ %s → %d %s" % (rel, st, str(body)[:120]))

    if not tree:
        print("\n❌ 一个文件都没成功，退出")
        sys.exit(1)

    # 4. 建 tree
    # 默认带 base_tree：保留仓库里已有但本地没有的文件（例如被 SKIP_PATHS 跳过的 workflow）。
    # 但 --reset 时不带 —— 那是「让仓库和本地完全一致」的语义，旧文件必须消失。
    tree_body = {"tree": tree}
    if parents and not a.reset:
        tree_body["base_tree"] = parents[0]
    elif a.reset:
        print("  --reset：不带 base_tree，仓库里多出来的旧文件会被清掉")
    st, tbody = api("POST", "/repos/%s/%s/git/trees" % (a.owner, a.repo), token, tree_body)
    if st != 201:
        print("❌ 建 tree 失败 %d: %s" % (st, tbody))
        sys.exit(1)
    print("\n✅ tree: %s" % tbody["sha"][:10])

    # 5. 建 commit
    payload = {
        "message": a.message,
        "tree": tbody["sha"],
    }
    if a.reset:
        # --reset：不要 parents，孤立 commit，随后强推覆盖历史
        print("  --reset：创建孤立 commit，丢弃旧历史")
    elif parents:
        payload["parents"] = parents
    st, cbody = api("POST", "/repos/%s/%s/git/commits" % (a.owner, a.repo), token, payload)
    if st != 201:
        print("❌ 建 commit 失败 %d: %s" % (st, cbody))
        sys.exit(1)
    print("✅ commit: %s" % cbody["sha"][:10])

    # 6. 更新 ref
    if parents:
        st, rbody = api("PATCH", "/repos/%s/%s/git/refs/heads/%s" % (a.owner, a.repo, a.branch), token, {
            "sha": cbody["sha"],
            "force": bool(a.reset),
        })
    else:
        st, rbody = api("POST", "/repos/%s/%s/git/refs" % (a.owner, a.repo), token, {
            "ref": "refs/heads/" + a.branch,
            "sha": cbody["sha"],
        })
    if st in (200, 201):
        print("✅ 分支 %s → %s" % (a.branch, cbody["sha"][:10]))
    else:
        print("❌ 更新分支失败 %d: %s" % (st, rbody))
        sys.exit(1)

    print("\n🎉 https://github.com/%s/%s" % (a.owner, a.repo))
    if failed:
        print("⚠ 有 %d 个文件失败：%s" % (len(failed), ", ".join(failed)))

    # 7. 设置 topics（标签）
    if not a.no_topics:
        names = [t.strip().lower() for t in a.topics.split(",") if t.strip()][:20]
        st, tbody = api("PUT", "/repos/%s/%s/topics" % (a.owner, a.repo), token, {"names": names})
        if st == 200:
            print("🏷  已设置 %d 个标签: %s" % (len(names), ", ".join(names)))
        else:
            print("⚠ 设置标签失败 %d: %s" % (st, tbody))


if __name__ == "__main__":
    main()
