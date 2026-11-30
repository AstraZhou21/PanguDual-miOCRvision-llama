# PanguDual · Vulkan 编译（Windows）
# 用法: .\build_vulkan.ps1 -Source D:\src\llama.cpp -Out D:\build-vulkan
param(
    [string]$Source = ".\src\llama.cpp",
    [string]$Out    = ".\build-vulkan",
    [string]$VulkanSdk = (Join-Path $PSScriptRoot "..\runtime\vulkan"),
    [string]$VcVars = ""
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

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

Write-Host "=== PanguDual Vulkan build ===" -ForegroundColor Cyan
Write-Host "源码: $Source"
Write-Host "输出: $Out"

if (-not (Test-Path (Join-Path $Source "CMakeLists.txt"))) {
    throw "源码目录里没有 CMakeLists.txt: $Source"
}
if (-not $VulkanSdk -or -not (Test-Path "$VulkanSdk\Bin\glslc.exe")) {
    throw "Vulkan SDK 无效（$VulkanSdk）。先跑 install_vulkan.ps1 或手动安装。"
}
if (-not $VcVars) { $VcVars = Find-VcVars }
if (-not $VcVars) { throw "找不到 vcvarsall.bat。装 Visual Studio 后重试，或用 -VcVars 指定。" }
$ninja = Find-Ninja
if (-not $ninja) { throw "找不到 ninja.exe" }
$cmake = Find-CMake
if (-not $cmake) { throw "找不到 cmake.exe" }

Write-Host "vcvars : $VcVars"
Write-Host "ninja  : $ninja"
Write-Host "cmake  : $cmake"
Write-Host "vulkan : $VulkanSdk"
Write-Host ""

# 导入 MSVC 环境（102 个变量）
Write-Host "导入 MSVC 环境..." -ForegroundColor Yellow
$envLines = cmd /c "call `"$VcVars`" x64 >nul 2>&1 && set"
foreach ($line in $envLines) {
    $i = $line.IndexOf("=")
    if ($i -gt 0) {
        $k = $line.Substring(0, $i)
        $v = $line.Substring($i + 1)
        Set-Item -Path "Env:$k" -Value $v -ErrorAction SilentlyContinue
    }
}
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw "cl.exe 不在 PATH，vcvars 导入失败"
}

$env:VULKAN_SDK = $VulkanSdk
$env:PATH = "$VulkanSdk\Bin;$env:PATH"

$av = @(
    "-S", (Resolve-Path $Source).Path,
    "-B", $Out,
    "-G", "Ninja",
    "-DCMAKE_MAKE_PROGRAM=$ninja",
    "-DCMAKE_C_COMPILER=cl.exe",
    "-DCMAKE_CXX_COMPILER=cl.exe",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DLLAMA_BUILD_EXAMPLES=ON",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_TOOLS=OFF",
    "-DLLAMA_BUILD_APP=OFF",
    "-DLLAMA_CURL=OFF",
    "-DGGML_CUDA=OFF",
    "-DGGML_VULKAN=ON",
    "-DVulkan_GLSLC_EXECUTABLE=$VulkanSdk\Bin\glslc.exe"
)

Write-Host "CMake 配置..." -ForegroundColor Yellow
& $cmake @av
if ($LASTEXITCODE -ne 0) { throw "CMake 配置失败（$LASTEXITCODE）" }

Write-Host ""
Write-Host "编译 llama-diffusion-cli（465 步，约 8 分钟）..." -ForegroundColor Yellow
& $ninja -C $Out llama-diffusion-cli
if ($LASTEXITCODE -ne 0) { throw "编译失败（$LASTEXITCODE）" }

Write-Host ""
Write-Host "编译 llama-server ..." -ForegroundColor Yellow
& $ninja -C $Out llama-server
if ($LASTEXITCODE -ne 0) { Write-Warning "llama-server 编译失败，但 diffusion-cli 可用" }

$bin = Join-Path $Out "bin"
Write-Host ""
Write-Host "=== 产物 ===" -ForegroundColor Green
if (Test-Path $bin) {
    Get-ChildItem $bin -File | Where-Object { $_.Extension -in ".exe", ".dll" } |
        Select-Object Name, @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 2) } } |
        Format-Table -AutoSize
}
Write-Host "完成。把 $bin 里的 exe 和 dll 复制到项目的 bin\ 目录即可。"
