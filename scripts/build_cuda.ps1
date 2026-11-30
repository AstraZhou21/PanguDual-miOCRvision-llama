# PanguDual · CUDA 编译（Windows）
#
# ⚠️ 未测试
#    本脚本按 nvcc 的标准流程编写，但在作者的机器上 **CUDA 编译没有跑通**
#    （CUDA 13.0.48 + MSVC 14.51 → cudafe++ ACCESS_VIOLATION）。
#    详见 docs/05-cuda.md。作者最终用的是 Vulkan 后端。
#    如果你的环境满足「MSVC 14.4x + CUDA 13.0」，理论上可以直接用。
#
# 用法:
#   .\build_cuda.ps1 -Source D:\src\llama.cpp -Out D:\build-cuda `
#                    -CudaRoot %RUNTIME%\cuda13
param(
    [string]$Source   = ".\src\llama.cpp",
    [string]$Out      = ".\build-cuda",
    [string]$CudaRoot = (Join-Path $PSScriptRoot "..\runtime\cuda13"),
    [string]$VcVars   = "",
    [switch]$SkipCheck
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# ---------------------------------------------------------------- 工具定位

function Find-VcVars {
    $roots = @("C:\Program Files\Microsoft Visual Studio", "D:\Program Files\Microsoft Visual Studio")
    foreach ($r in $roots) {
        if (-not (Test-Path $r)) { continue }
        $hit = Get-ChildItem $r -Recurse -Filter "vcvarsall.bat" -ErrorAction SilentlyContinue |
               Where-Object { $_.FullName -match '\\VC\\Auxiliary\\Build\\' } |
               Sort-Object FullName -Descending | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return $null
}

function Find-Ninja {
    $roots = @("C:\Program Files\Microsoft Visual Studio", "D:\Program Files\Microsoft Visual Studio")
    foreach ($r in $roots) {
        if (-not (Test-Path $r)) { continue }
        $hit = Get-ChildItem $r -Recurse -Filter "ninja.exe" -ErrorAction SilentlyContinue |
               Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    $cmd = Get-Command ninja -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Find-CMake {
    $cmd = Get-Command cmake -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in @(
    "$PSScriptRoot\..\runtime\python\Scripts\cmake.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\Scripts\cmake.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\Scripts\cmake.exe"
)) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

# ---------------------------------------------------------------- 前置检查

Write-Host "=== PanguDual CUDA build ===" -ForegroundColor Cyan
Write-Host "源码: $Source"
Write-Host "输出: $Out"
Write-Host "CUDA: $CudaRoot"
Write-Host ""

if (-not (Test-Path (Join-Path $Source "CMakeLists.txt"))) {
    throw "源码目录里没有 CMakeLists.txt: $Source"
}

$nvcc = Join-Path $CudaRoot "bin\nvcc.exe"
if (-not (Test-Path $nvcc)) {
    throw "找不到 nvcc: $nvcc`n先跑 scripts\install_cuda_slim.py，或用 -CudaRoot 指定"
}
$hostConfig = Join-Path $CudaRoot "include\crt\host_config.h"
if (-not (Test-Path $hostConfig)) {
    throw "缺 crt/host_config.h —— CUDA 安装不完整（少 cuda_crt 组件）"
}

if (-not $VcVars) { $VcVars = Find-VcVars }
if (-not $VcVars) { throw "找不到 vcvarsall.bat" }
$ninja = Find-Ninja
$cmake = Find-CMake
if (-not $ninja) { throw "找不到 ninja.exe" }
if (-not $cmake) { throw "找不到 cmake.exe" }

Write-Host "vcvars: $VcVars"
Write-Host "ninja : $ninja"
Write-Host "cmake : $cmake"
Write-Host ""

# 导入 MSVC 环境
Write-Host "导入 MSVC 环境..." -ForegroundColor Yellow
$envLines = cmd /c "call `"$VcVars`" x64 >nul 2>&1 && set"
foreach ($line in $envLines) {
    $i = $line.IndexOf("=")
    if ($i -gt 0) {
        Set-Item -Path "Env:$($line.Substring(0,$i))" -Value $line.Substring($i + 1) -ErrorAction SilentlyContinue
    }
}

# ---------------------------------------------------------------- 版本体检
#
# 这是本脚本最有价值的部分：在花 20 分钟编译之前，先判断
# cudafe++ 会不会崩。崩的判断依据是 MSVC 主版本号。

$msvcVer = $env:VCToolsVersion
Write-Host ""
Write-Host "MSVC 版本: $msvcVer"

$bad = $false
if ($msvcVer) {
    $major = [int]($msvcVer.Split('.')[0])
    $minor = [int]($msvcVer.Split('.')[1])
    if ($major -gt 14 -or ($major -eq 14 -and $minor -ge 50)) {
        $bad = $true
        Write-Host ""
        Write-Host "⚠️  检测到 MSVC $msvcVer" -ForegroundColor Red
        Write-Host "   CUDA 13.0.48 的 cudafe++ 只支持到 MSVC 14.4x。"
        Write-Host "   用这个版本编译会崩：nvcc error : 'cudafe++' died with status 0xC0000005"
        Write-Host ""
        Write-Host "   三个选择：" -ForegroundColor Yellow
        Write-Host "     A. 装 VS 2022（MSVC 14.4x）→ 100% 可用，但 3~5 GB / 30 分钟"
        Write-Host "     B. 改用 Vulkan 后端 → 约 70~80% 性能，289 MB / 5 分钟（推荐）"
        Write-Host "     C. 继续试（大概率崩）"
        Write-Host ""
        if (-not $SkipCheck) {
            $ans = Read-Host "继续试？(y/N)"
            if ($ans -ne "y") {
                Write-Host "已取消。用 scripts\build_vulkan.ps1 走 Vulkan。"
                exit 0
            }
        }
    }
}
if (-not $bad) {
    Write-Host "✅ MSVC 版本在 CUDA 13.0 支持范围内" -ForegroundColor Green
}

# ---------------------------------------------------------------- CMake 配置

$env:CUDA_PATH = $CudaRoot
$env:CUDACXX  = $nvcc
$env:PATH = "$CudaRoot\bin;$env:PATH"

$av = @(
    "-S", (Resolve-Path $Source).Path,
    "-B", $Out,
    "-G", "Ninja",
    "-DCMAKE_MAKE_PROGRAM=$ninja",
    "-DCMAKE_C_COMPILER=cl.exe",
    "-DCMAKE_CXX_COMPILER=cl.exe",
    "-DCMAKE_CUDA_COMPILER=$nvcc",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_EXAMPLES=ON",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_TOOLS=OFF",
    "-DLLAMA_BUILD_APP=OFF",
    "-DLLAMA_CURL=OFF",
    "-DGGML_CUDA=ON",
    "-DGGML_VULKAN=OFF",
    "-DCUDAToolkit_ROOT=$CudaRoot",
    # 绕过 host_config.h 里的 MSVC 版本检查（治标不治本，崩的是 cudafe++ 本身）
    "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler",
    # 显式指定 host 编译器目录，避免 nvcc 猜错
    "-DCMAKE_CUDA_HOST_COMPILER=$(Join-Path (Split-Path (Split-Path $env:VCToolsInstallDir -Parent) -Parent) 'bin\Hostx64\x64\cl.exe')"
)

Write-Host ""
Write-Host "CMake 配置..." -ForegroundColor Yellow
& $cmake @av
if ($LASTEXITCODE -ne 0) {
    throw "CMake 配置失败（$LASTEXITCODE）。常见原因：crt/host_config.h 缺失、nvcc 路径不对。"
}

# ---------------------------------------------------------------- 编译

Write-Host ""
Write-Host "编译 llama-diffusion-cli（CUDA 版，约 30~45 分钟）..." -ForegroundColor Yellow
Write-Host "  提示：CUDA 版比 CPU 版慢 3~5 倍，因为每个 .cu 都要过 nvcc 两遍（host + device）"
Write-Host ""

$sw = [Diagnostics.Stopwatch]::StartNew()
& $ninja -C $Out llama-diffusion-cli
$code = $LASTEXITCODE
$sw.Stop()

if ($code -ne 0) {
    Write-Host ""
    Write-Host "❌ 编译失败（$code），耗时 $([math]::Round($sw.Elapsed.TotalSeconds)) 秒" -ForegroundColor Red
    Write-Host ""
    Write-Host "如果报错是下面这句，就是 MSVC 版本不兼容（本脚本开头已经预警过）：" -ForegroundColor Yellow
    Write-Host "  nvcc error : 'cudafe++' died with status 0xC0000005 (ACCESS_VIOLATION)"
    Write-Host ""
    Write-Host "→ 装 VS 2022 再用本脚本，或改用 scripts\build_vulkan.ps1"
    exit 1
}

Write-Host ""
Write-Host "✅ 编译成功，耗时 $([math]::Round($sw.Elapsed.TotalSeconds)) 秒" -ForegroundColor Green

# ---------------------------------------------------------------- 产物

$bin = Join-Path $Out "bin"
Write-Host ""
Write-Host "=== 产物 ===" -ForegroundColor Green
if (Test-Path $bin) {
    Get-ChildItem $bin -File | Where-Object { $_.Extension -in ".exe", ".dll" } |
        Select-Object Name, @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 2) } } |
        Format-Table -AutoSize

    Write-Host "运行时需要 CUDA 的 DLL，从 $CudaRoot\bin 复制到 $bin：" -ForegroundColor Yellow
    Write-Host "  cublas64_13.dll / cublasLt64_13.dll / cudart64_13.dll"
    if (Test-Path "$CudaRoot\bin\cudart64_13.dll") {
        Copy-Item "$CudaRoot\bin\*.dll" $bin -Force -ErrorAction SilentlyContinue
        Write-Host "  已自动复制 ✅"
    }
}

Write-Host ""
Write-Host "验证：" -ForegroundColor Yellow
Write-Host "  & `"$bin\llama-diffusion-cli.exe`" --list-devices"
Write-Host "  （应该看到 CUDA0: NVIDIA ...）"
Write-Host ""
Write-Host "跑一次扩散（128 token）：" -ForegroundColor Yellow
Write-Host "  & `"$bin\llama-diffusion-cli.exe`" -m <model.gguf> -c 2048 -ub 128 -p `"你好`" ``"
Write-Host "      --diffusion-block-length 32 --diffusion-small-block 8 ``"
Write-Host "      --diffusion-confidence-threshold 0.9 -ngl 99 --temp 0"
