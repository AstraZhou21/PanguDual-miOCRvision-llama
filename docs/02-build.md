# 02 · 编译：CPU → Vulkan，以及 CUDA 为什么编不过

## 前置条件

| 组件 | 版本要求 | 本机实测 |
|---|---|---|
| Windows | 10/11 x64 | 11 |
| MSVC | 2019/2022（CUDA 路线）<br>任意（Vulkan/CPU 路线） | VS 18 Community，`14.51.36231` |
| CMake | ≥ 3.20 | 4.4.5 |
| Ninja | 任意 | VS 自带 |
| Python | ≥ 3.10（仅下载用） | 3.12.14 |

`vcvarsall.bat` 在 **D 盘**（VS 装在 D 盘时容易找错）：

```
D:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvarsall.bat
```

Ninja 在：

```
D:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe
```

---

## 第一步：拿源码（国内网络）

`codeload.github.com` / `github.com/archive` 基本不可用（极慢或卡死）。可用的只有：

```python
# list API 拿完整文件树（30 秒，3846 个 blob）
https://api.github.com/repos/ggml-org/llama.cpp/git/trees/b11719?recursive=1

# jsDelivr 逐文件拉（唯一稳定通道）
https://gcore.jsdelivr.net/gh/ggml-org/llama.cpp@b11719/<path>
https://fastly.jsdelivr.net/gh/ggml-org/llama.cpp@b11719/<path>
```

**已试过但失败的镜像**（别再浪费时间）：

| 镜像 | 实测结果 |
|---|---|
| ghproxy.net | 0.01 MB/s |
| gh-proxy.com | 0.06 MB/s |
| ghproxy.cc | 返回 127 字节错误页 |
| ghfast.top | SSL 超时 |
| gitee 镜像 | 405 |
| gitcode | 返回 HTML（要 cookie） |
| `cdn.jsdelivr.net` | 10054 连接重置 |

`scripts/download_models.py` 里没有源码下载，需要单独跑（或用 git clone 如果有代理）。

**坑**：jsDelivr 批量下载会有约 1% 的文件 403（全是 `examples/llama.android/*`、`*.jar`、`*.sh`）。这些不影响编译，但**必须检查** `tools/CMakeLists.txt`、`pocs/CMakeLists.txt`、`src/llama-memory.h` 这几个关键文件在不在，缺了 CMake 会报错。

---

## 第二步：打补丁

```bash
git apply patch/pangu-diffusion-llamacpp.patch
```

补丁改 9 个文件、18 个 hunk：

| 文件 | 内容 |
|---|---|
| `common/arg.cpp` | 新增 `--diffusion-*` 参数 |
| `common/common.h` | `diffusion_params` 结构 |
| `conversion/pangu.py` | 转换脚本 |
| `examples/diffusion/diffusion-cli.cpp` | 新 CLI |
| `examples/diffusion/diffusion.cpp` | 块扩散实现（744 行） |
| `examples/diffusion/diffusion.h` | 接口 |
| `gguf-py/gguf/constants.py` | 常量 |
| `gguf-py/gguf/gguf_writer.py` | 写入器 |
| `src/llama-arch.cpp` | `LLM_ARCH_PANGU_EMBED` |

**如果 `git apply` 失败**（版本微调导致行号偏移），用模糊定位的 Python applier。本仓库提供的 `patch/upstream-diffusion.cpp` 是打过补丁的完整文件，可以直接覆盖。

**已知的补丁 bug**：`diffusion.cpp` 的 hunk#2 应用后会出现两处重复（`return num_transfer_tokens; }` 重复一次、`diffusion_generate` 签名重复一次），导致 495 行之后所有代码落到函数外，编译报 `error C2065: "params": 未声明的标识符`。手工删掉重复的两处即可。

---

## 第三步 A：CPU 编译（最快验证，10 分钟）

```powershell
.\scripts\build_cpu.ps1
```

关键 CMake 参数：

```powershell
$av = @(
  "-S", $src, "-B", $build, "-G", "Ninja",
  "-DCMAKE_MAKE_PROGRAM=$ninja",
  "-DCMAKE_C_COMPILER=cl.exe",
  "-DCMAKE_CXX_COMPILER=cl.exe",
  "-DCMAKE_BUILD_TYPE=Release",
  "-DLLAMA_BUILD_EXAMPLES=ON",
  "-DLLAMA_BUILD_TESTS=OFF",
  "-DLLAMA_BUILD_TOOLS=OFF",    # 缺 tools/tts 等子目录
  "-DLLAMA_BUILD_APP=OFF",      # 缺 app/llama.cpp
  "-DLLAMA_CURL=OFF",
  "-DGGML_CUDA=OFF"
)
& $cmake @av
```

**必须用 PowerShell 数组传参**，否则含空格的路径（`Program Files`）会被拆碎。

还要把 `CMakeLists.txt` 第 250 行的 `add_subdirectory(pocs)` 注释掉（`pocs/vdot/vdot.cpp` 拉不下来）：

```cmake
if (LLAMA_BUILD_COMMON AND LLAMA_BUILD_EXAMPLES)
    add_subdirectory(examples)
    # add_subdirectory(pocs)  # 跳过：只影响性能测试程序
endif()
```

编译：

```powershell
cmd /c "call `"$vcvars`" x64 >nul 2>&1 && set" | ForEach-Object { ... }  # 导入 102 个环境变量
& $ninja -C $build llama-diffusion-cli
```

**不导入 vcvars 的报错**：`fatal error C1083: 无法打开包括文件: "memory"`。

---

## 第三步 B：Vulkan 编译（GPU，推荐）

### 装 Vulkan SDK（289 MB，70 秒）

```powershell
$exe = "vulkan-sdk.exe"
Start-Process -FilePath $exe -ArgumentList @(
  '--accept-licenses','--default-answer','--confirm-command',
  '--root','<项目>\runtime\vulkan','install'
) -Verb RunAs -Wait
```

**必须提权**，否则 Qt Installer Framework 报：

```
installationError : Error : Cannot elevate access rights while running from command line.
```

### 编译

```powershell
$env:VULKAN_SDK = "<项目>\runtime\vulkan"
$env:PATH = "$env:VULKAN_SDK\Bin;$env:PATH"
# 其余参数同 CPU，加一行：
# "-DGGML_VULKAN=ON"
```

成功时会打印：

```
-- Found Vulkan: .../vulkan-1.lib (found version "1.4.363")
-- GL_KHR_cooperative_matrix supported by glslc
-- GL_NV_cooperative_matrix2 supported by glslc
-- GL_EXT_float_e4m3 supported by glslc
-- Including Vulkan backend
```

编译 465 步，8 分钟左右。产物：

| 文件 | 大小 |
|---|---|
| `ggml-vulkan.dll` | 39.6 MB |
| `llama-common.dll` | 8.4 MB |
| `llama.dll` | 2.86 MB |
| `ggml-cpu.dll` | 1.04 MB |
| `llama-diffusion-cli.exe` | 0.1 MB |

跑之前要 `-ngl 99` 把所有层放 GPU。

---

## 为什么不用 CUDA：`cudafe++` 崩溃的完整排查

想省事直接上 CUDA，结果卡在：

```
nvcc error : 'cudafe++' died with status 0xC0000005 (ACCESS_VIOLATION)
```

排查过程（**全部排除**）：

| 尝试 | 结果 |
|---|---|
| `-allow-unsupported-compiler` 绕过版本检查 | 仍崩 |
| `-ccbin <MSVC 14.51 路径>` 显式指定 | 仍崩 |
| `TMP`/`TEMP` 改到 `D:\tmp`（排除长路径/中文） | 仍崩 |
| 纯 kernel（`__global__ void k(float*a){a[0]=1.0f;}`，零 include） | 仍崩 |
| `dumpbin /dependents cudafe++.exe` | 只依赖 USER32/KERNEL32，不缺 DLL |
| `cudafe++.exe --version` | ✅ 能正常打印 |

**根因**：CUDA 13.0.48 的 `cudafe++`（Edison Design Group C/C++ 前端 6.6）硬编码支持到 **MSVC 14.4x（VS 2022）**。遇到 MSVC 14.51（VS 18）时，它的预处理器内部结构体布局不同 → 访问越界 → `0xC0000005`。

`crt/host_config.h:164` 的版本检查拦不住它，也说明它本来就不打算支持新编译器：

```
#error: -- unsupported Microsoft Visual Studio version!
         Only the versions between 2019 and 2022 (inclusive) are supported!
```

**三条路**：

| 路线 | 代价 | 性能 |
|---|---|---|
| 装 VS 2022 Build Tools | 3~5 GB / 20~40 分钟 | 100% |
| **Vulkan 后端** | 289 MB / 10 分钟 | ~70~80% |
| 放弃 GPU | 0 | 1.55 tok/s |

本项目选 Vulkan。

### 精简 CUDA 安装（如果以后要装 VS 2022）

不用下 3 GB 的完整 installer，`redistrib_13.0.0.json` 里有组件清单，只下必需的 5 个包：

```bash
python scripts/install_cuda_slim.py
```

| 组件 | 大小 |
|---|---|
| `cuda_nvcc` | 27.8 MB |
| `cuda_cudart` | 2.7 MB |
| `cuda_crt` | 0.14 MB（`crt/host_config.h` 在这里！） |
| `cuda_cccl` | 3.0 MB |
| `libcublas` | 381.3 MB |
| **合计** | **415 MB** |

清单地址：

```
https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.0.json
```

每个 zip 里都套了一层 `<pkg>-windows-x86_64-<ver>-archive/`，要剥掉再合并。

**坑**：`include/host_config.h` 是个转发头（内容只有 `#include "crt/host_config.h"`），真实文件在 `cuda_crt` 组件里。只装 `cuda_cudart` 会报 `fatal error C1083: 无法打开包括文件: "crt/host_config.h"`。

---

## 常见编译错误

| 报错 | 原因 | 解法 |
|---|---|---|
| `C1083: 无法打开包括文件: "memory"` | 没导入 vcvars 环境 | `cmd /c "call vcvarsall.bat x64 && set"` |
| `C1083: 无法打开包括文件: "llama-memory.h"` | jsDelivr 漏下 | 从 `_tree.json` 补下 |
| `C2065: "cout": 未声明的标识符` | 缺 `#include <iostream>` | 加上 |
| `'丁' is not recognized` | `.bat` 里有中文注释，cmd 用 GBK 读 | 注释全改 ASCII，或改用 PowerShell |
| `Running '<ninja path> --version' failed` | 路径含空格被拆 | PowerShell 数组传参 |
| `add_subdirectory given source "pocs"` | 目录不存在 | 注释掉该行 |
| `tools/CMakeLists.txt:30` 缺子目录 | 没下全 | `-DLLAMA_BUILD_TOOLS=OFF` |

---

## 验证编译产物

```bash
llama-diffusion-cli.exe --help | findstr diffusion
```

应该看到：

```
--diffusion-steps N               (default: 128)
--diffusion-algorithm N           (default: 4)
--diffusion-block-length N        (default: 0)     ← 必须显式给 32
--diffusion-small-block N         (default: 0)
--diffusion-confidence-threshold  (default: 0.0)
--diffusion-n-seq N               (default: 1)
--diffusion-visual
--diffusion-eps
--diffusion-alg-temp
--diffusion-cfg-scale
--diffusion-add-gumbel-noise
```

设备列表：

```bash
llama-diffusion-cli.exe --list-devices
```

```
Vulkan0: <你的独显> (7899 MiB, 7131 MiB free)
Vulkan1: Intel(R) RaptorLake-S Mobile Graphics Controller (12102 MiB, 11334 MiB free)
```

---

下一篇：[03-vision.md](03-vision.md) —— OCR 链路。
