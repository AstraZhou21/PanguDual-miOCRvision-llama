# 06 · CUDA 后端：可行性与未验证的编译方案

> **状态：本文的编译方案未经测试。**
>
> 作者在目标机器上**没能编译成功**（CUDA 13.0.48 + MSVC 14.51 → `cudafe++` 崩溃）。
> 下文给出的是**基于错误信息的推断**和**标准 nvcc 流程**，不是实测通过的路径。
> 实际能跑通的是 [Vulkan 后端](02-build.md)，性能约为 CUDA 的 70~80%。

---

## 为什么写这一篇

Vulkan 后端能跑，但有三个客观短板：

| 短板 | 影响 |
|---|---|
| Vulkan 的 matmul kernel 比 cuBLAS 弱 | 大矩阵乘慢 15~25% |
| 没有 Tensor Core 的 INT4/FP8 路径 | Q4_K_M 的反量化是软件实现 |
| 驱动层多一层转换 | 首次加载慢、显存碎片多 |

如果你的机器能上 CUDA，同样的模型大概能再快 **20~30%**。这一篇就是把那条路写清楚，谁的环境合适谁去试。

---

## 可行性判断：看 MSVC 版本

**这是唯一的分水岭。**

CUDA 13.0.48 的 device 前端 `cudafe++` 只认识 MSVC 2019~2022（14.2x~14.4x）。遇到 14.5x 它不会报"版本不支持"，而是**直接段错误**：

```
nvcc error : 'cudafe++' died with status 0xC0000005 (ACCESS_VIOLATION)
```

### 判断表

| MSVC 版本 | 来源 | 能否用 CUDA 13.0.48 |
|---|---|---|
| 14.2x | VS 2019 | ✅ |
| 14.3x / 14.4x | VS 2022 (17.0~17.11) | ✅ |
| **14.5x** | **VS 2026 / VS 18** | ❌ **必崩** |

查自己版本：

```powershell
cmd /c "call `"<VS 安装目录>\VC\Auxiliary\Build\vcvarsall.bat`" x64 >nul && echo %VCToolsVersion%"
```

输出 `14.51.36231` 就是 14.5x → 走 Vulkan，别折腾 CUDA。

### 试过的绕过方案（全部无效）

如果有人告诉你「加 `-allow-unsupported-compiler` 就行」，那是针对**旧版** nvcc 的。CUDA 13.0.48 上这条路走不通，下面是作者亲测的完整失败清单：

| 尝试 | 结果 |
|---|---|
| `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler` | 绕过 `host_config.h` 的 `#error`，但 `cudafe++` 仍崩 |
| `-ccbin <MSVC 14.51 bin 目录>` | 仍崩 |
| `TMP` / `TEMP` 改到短路径（排除中文路径 / 长路径） | 仍崩 |
| 纯 kernel 测试（`__global__ void k(float*a){a[0]=1.0f;}`，零 include） | 仍崩 |
| `dumpbin /dependents cudafe++.exe` | 只依赖 `USER32.dll` / `KERNEL32.dll`，不缺 DLL |
| `cudafe++.exe --version` | **能正常打印**（`Cuda compilation tools, release 13.0, V13.0.48`） |
| 装 VS 2022 BuildTools | `winget search "Visual Studio 2022 Build Tools"` 找不到包 |

**结论**：这是 `cudafe++` 二进制内部的 ABI 假设问题，不是配置问题，从外部绕不过去。

---

## 方案 A：装 VS 2022（理论可行，未测试）

### 1. 装 VS 2022 BuildTools

```powershell
# 下引导器（约 4.5 MB）
Invoke-WebRequest -Uri "https://aka.ms/vs/17/release/vs_BuildTools.exe" `
                  -OutFile "$env:TEMP\vs_BuildTools.exe"

# 只装 C++ 编译器和 Windows SDK（3~5 GB）
Start-Process "$env:TEMP\vs_BuildTools.exe" -ArgumentList `
    '--quiet', '--wait', '--norestart', `
    '--add', 'Microsoft.VisualStudio.Workload.VCTools', `
    '--includeRecommended' -Verb RunAs -Wait
```

装完 `VCToolsVersion` 应变成 `14.4x`。

### 2. 用新版本编译

```powershell
# 手动指向 VS 2022 的 vcvarsall
.\scripts\build_cuda.ps1 `
    -Source  D:\src\llama.cpp `
    -Out     D:\build-cuda `
    -CudaRoot <项目>\runtime\cuda13 `
    -VcVars  "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
```

### 3. 预期结果（**推断，非实测**）

| 项 | 推断值 | 依据 |
|---|---|---|
| 编译耗时 | 30~45 分钟 | CUDA 版每个 `.cu` 过两遍 nvcc |
| 扩散 128 token | **8~9 秒** | Vulkan 11.3 秒 × 0.75 |
| 自回归 128 token | **2.1~2.3 秒** | Vulkan 2.6 秒 × 0.85（自回归是带宽瓶颈，收益小） |
| 显存占用 | 6.2 GB | 与 Vulkan 相同（权重 4.59 + KV 1.1 + 缓冲） |

**注意**：扩散的收益比自回归大，因为扩散是 compute-bound（矩阵乘打满），自回归是 memory-bound（带宽定死）。这也从侧面印证了 [01-architecture.md](01-architecture.md) 里的带宽分析。

---

## 方案 B：装 CUDA 12.x（另一条路，未测试）

如果不想装 VS 2022，可以反过来降 CUDA。CUDA **12.6** 对 MSVC 的支持上限更高（官方标 14.4x，但 12.6.3 之后放宽了），社区有 `12.6 + MSVC 14.5x` 成功的报告——**未经验证**。

风险：
- llama.cpp b11719 的 CUDA 代码可能用到 13.x 才有的 API（`cudaMallocAsync` 的 pool 语义、`__nv_fp8_e4m3` 等）
- 需要改 `ggml/src/ggml-cuda/CMakeLists.txt` 里的架构检测
- 驱动兼容：本机驱动 610.88 支持 CUDA 13，降级无碍

**不推荐**，除非你已经有 12.x 环境。

---

## 方案 C：改用 Vulkan（已实测可用）

```powershell
.\scripts\install_vulkan.ps1 -Dest <项目>\runtime\vulkan
$env:VULKAN_SDK = "<项目>\runtime\vulkan"
.\scripts\build_vulkan.ps1 -Source D:\src\llama.cpp -Out D:\build-vulkan
```

实测数据（[README 实测表](../README.md)）：

| 配置 | 128 token 耗时 |
|---|---|
| Vulkan 自回归 | 2.6 秒 |
| Vulkan 扩散 `small=8 th=0.9` | 11.3 秒 |

**这套是唯一在本机跑通并留下完整实测的路径。**

---

## 三个后端的对比

| | CPU | Vulkan | CUDA |
|---|---|---|---|
| 状态 | ✅ 实测可用 | ✅ **实测可用** | ⚠️ **未测试** |
| 前置条件 | MSVC | Vulkan SDK 289 MB | CUDA 13 + MSVC 14.4x |
| 编译耗时 | 8 分钟 | 8 分钟 | 30~45 分钟 |
| 自回归 128 token | 2.6 秒 | 2.6 秒 | ~2.2 秒（推断） |
| 扩散 128 token | 82 秒 | **11.3 秒** | ~8.5 秒（推断） |
| 扩散 vs 自回归 | 31× 慢 | **4.3× 慢** | ~3.9× 慢（推断） |
| 显存占用 | 0 | 6.2 GB | 6.2 GB |
| 适合 | 冒烟测试 | **日常使用** | 追求极致（需折腾） |

---

## 如果 CUDA 编译成功，怎么验证

```powershell
$bin = "D:\build-cuda\bin\llama-diffusion-cli.exe"

# 1. 设备识别
& $bin --list-devices
# 期望：CUDA0: NVIDIA GeForce ... (7899 MiB, ...)

# 2. 自回归基线
& $bin -m pangu-diffusion-q4km.gguf -c 2048 -ub 128 -p "你好" `
       --diffusion-block-length 0 -ngl 99 --temp 0
# 期望：2.0~2.4 秒

# 3. 扩散
& $bin -m pangu-diffusion-q4km.gguf -c 2048 -ub 128 -p "你好" `
       --diffusion-block-length 32 --diffusion-small-block 8 `
       --diffusion-confidence-threshold 0.9 -ngl 99 --temp 0
# 期望：8~9 秒

# 4. 显存检查（另一个窗口）
nvidia-smi --query-gpu=memory.used --format=csv
# 期望：6200 MiB 左右
```

如果第 3 步跑出来比 Vulkan 还慢，说明 CUDA 后端没吃满，先看 `--list-devices` 是否选中了独显（别选到 Intel 核显）。

---

## 已知会踩的编译错误

按出现概率排序：

| 错误 | 原因 | 解法 |
|---|---|---|
| `cudafe++ died with status 0xC0000005` | MSVC 14.5x | 装 VS 2022 |
| `#error: -- unsupported Microsoft Visual Studio version!` | 同上，`host_config.h` 拦的 | `-allow-unsupported-compiler`（只是让它继续跑到下一关） |
| `无法打开包括文件: "crt/host_config.h"` | CUDA 安装缺 `cuda_crt` 组件 | 用 `install_cuda_slim.py` 或补下该组件 |
| `无法打开包括文件: "cuda_runtime.h"` | `CUDAToolkit_ROOT` 没设 | `-DCUDAToolkit_ROOT=<cuda 根目录>` |
| `ptxas fatal : Value 'sm_120' is not defined` | 显卡太新，CUDA 版本不认识 | 升 CUDA；5060 是 sm_120，要 CUDA 12.8+ |
| 编译过了但加载报 `CUDA driver version is insufficient` | 驱动太旧 | 升驱动到 570+ |
| `ggml-cuda.dll` 加载失败 | 缺 `cublas64_13.dll` | 从 `<cuda>\bin` 复制三个 DLL 到 exe 旁边 |

---

## 一句话总结

**MSVC 14.4x + CUDA 13.0 → 值得试（本文给了脚本，但未验证）。**
**MSVC 14.5x → 别试，直接 Vulkan。**
