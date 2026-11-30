# PanguDual · CPU 编译（最快验证，10 分钟）
# 用法: .\build_cpu.ps1 -Source D:\src\llama.cpp -Out D:\build-cpu
param(
    [string]$Source = ".\src\llama.cpp",
    [string]$Out    = ".\build-cpu",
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

Write-Host "=== PanguDual CPU build ===" -ForegroundColor Cyan

if (-not (Test-Path (Join-Path $Source "CMakeLists.txt"))) {
    throw "源码目录里没有 CMakeLists.txt: $Source"
}
if (-not $VcVars) { $VcVars = Find-VcVars }
if (-not $VcVars) { throw "找不到 vcvarsall.bat" }
$ninja = Find-Ninja
$cmake = Find-CMake
if (-not $ninja) { throw "找不到 ninja.exe" }
if (-not $cmake) { throw "找不到 cmake.exe" }

# 打补丁前先确认 pocs 已注释（缺 pocs/vdot/vdot.cpp 会卡住配置）
$cml = Join-Path $Source "CMakeLists.txt"
$txt = Get-Content $cml -Raw -Encoding UTF8
if ($txt -match '(?m)^\s*add_subdirectory\(pocs\)') {
    Write-Host "注释掉 add_subdirectory(pocs) ..." -ForegroundColor Yellow
    $txt = $txt -replace '(?m)^(\s*)add_subdirectory\(pocs\)', '$1# add_subdirectory(pocs)  # 缺 vdot.cpp'
    Set-Content $cml $txt -Encoding UTF8 -NoNewline
}

Write-Host "导入 MSVC 环境..." -ForegroundColor Yellow
$envLines = cmd /c "call `"$VcVars`" x64 >nul 2>&1 && set"
foreach ($line in $envLines) {
    $i = $line.IndexOf("=")
    if ($i -gt 0) {
        Set-Item -Path "Env:$($line.Substring(0,$i))" -Value $line.Substring($i + 1) -ErrorAction SilentlyContinue
    }
}
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw "cl.exe 不在 PATH" }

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
    "-DGGML_VULKAN=OFF"
)

Write-Host "CMake 配置..." -ForegroundColor Yellow
& $cmake @av
if ($LASTEXITCODE -ne 0) { throw "CMake 配置失败（$LASTEXITCODE）" }

Write-Host ""
Write-Host "编译 llama-diffusion-cli ..." -ForegroundColor Yellow
& $ninja -C $Out llama-diffusion-cli
if ($LASTEXITCODE -ne 0) { throw "编译失败（$LASTEXITCODE）" }

Write-Host ""
Write-Host "=== 产物 ===" -ForegroundColor Green
$bin = Join-Path $Out "bin"
if (Test-Path $bin) {
    Get-ChildItem $bin -File | Select-Object Name,
        @{n = 'MB'; e = { [math]::Round($_.Length / 1MB, 2) } } | Format-Table -AutoSize
}
Write-Host "完成。CPU 版约 1.55 tok/s（7B Q4），只用于验证功能。"
