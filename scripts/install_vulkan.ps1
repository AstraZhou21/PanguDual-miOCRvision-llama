# 下载并静默安装 Vulkan SDK（Windows，约 289 MB）
# 用法: .\install_vulkan.ps1 -Dest %RUNTIME%\vulkan
param(
    [string]$Dest = (Join-Path $PSScriptRoot "..\runtime\vulkan"),
    [string]$Cache = "$env:TEMP\vulkan-sdk.exe"
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Fetch-Dual {
    param([string]$Url, [string]$Out, [int]$Parts = 8, [int]$ChunkMB = 8)
    $chunk = $ChunkMB * 1MB
    $head = Invoke-WebRequest -Uri $Url -Method Head -UseBasicParsing -TimeoutSec 60
    $len = [int64]$head.Headers['Content-Length']
    if ($len -le 0) { throw "拿不到 Content-Length: $Url" }
    $n = [Math]::Ceiling($len / $chunk)
    Write-Host ("  {0:N0} 字节，{1} 片" -f $len, $n)
    $dir = Split-Path $Out -Parent
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $tmp = "$Out.parts"
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    New-Item -ItemType Directory -Path $tmp -Force | Out-Null

    $jobs = @()
    for ($i = 0; $i -lt $n; $i++) {
        $from = [int64]$i * $chunk
        $to = [Math]::Min($from + $chunk - 1, $len - 1)
        $dst = Join-Path $tmp ("{0:D4}.part" -f $i)
        $jobs += @{ From = $from; To = $to; Dst = $dst }
    }

    $sw = [Diagnostics.Stopwatch]::StartNew()
    $jobs | ForEach-Object -ThrottleLimit $Parts -Parallel {
        $r = Invoke-WebRequest -Uri $using:Url -Headers @{ Range = "bytes=$($_.From)-$($_.To)" } `
                               -OutFile $_.Dst -UseBasicParsing -TimeoutSec 300
    }
    $sw.Stop()

    $fs = [System.IO.File]::Create($Out)
    try {
        Get-ChildItem $tmp -Filter "*.part" | Sort-Object Name | ForEach-Object {
            $bytes = [System.IO.File]::ReadAllBytes($_.FullName)
            $fs.Write($bytes, 0, $bytes.Length)
        }
    } finally { $fs.Close() }
    Remove-Item $tmp -Recurse -Force

    $got = (Get-Item $Out).Length
    Write-Host ("  完成 {0:N0} 字节，{1:N0} 秒" -f $got, $sw.Elapsed.TotalSeconds)
    if ($got -ne $len) { throw "大小不符：期望 $len，实际 $got" }
}

Write-Host "=== Vulkan SDK 安装 ===" -ForegroundColor Cyan

# 1. 查最新版
Write-Host "查询最新版本..."
$meta = (Invoke-WebRequest -Uri "https://vulkan.lunarg.com/sdk/latest/windows.json" `
                           -UseBasicParsing -TimeoutSec 30).Content | ConvertFrom-Json
$ver = $meta.windows
if (-not $ver) { throw "拿不到版本号" }
Write-Host "最新版: $ver"

$url = "https://sdk.lunarg.com/sdk/download/$ver/windows/vulkan-sdk.exe"

# 2. 下载
if (-not (Test-Path $Cache) -or (Get-Item $Cache).Length -lt 100MB) {
    Write-Host "下载 $url"
    Fetch-Dual -Url $url -Out $Cache -Parts 8 -ChunkMB 8
} else {
    Write-Host "复用已下载: $Cache"
}

# 3. 静默安装（必须提权，否则报 Cannot elevate access rights）
Write-Host "安装到 $Dest ..."
Write-Host "  （UAC 会弹窗，点「是」）" -ForegroundColor Yellow
$args = @(
    '--accept-licenses', '--default-answer', '--confirm-command',
    '--root', $Dest, 'install'
)
$p = Start-Process -FilePath $Cache -ArgumentList $args -Verb RunAs -Wait -PassThru
if ($p.ExitCode -ne 0) {
    throw "安装失败，exit=$($p.ExitCode)。看 %TEMP%\vulkansdk-*.log"
}

# 4. 验证
$glslc = Join-Path $Dest "Bin\glslc.exe"
if (Test-Path $glslc) {
    Write-Host ""
    Write-Host "✅ Vulkan SDK 已安装" -ForegroundColor Green
    Write-Host "  glslc: $glslc"
    & $glslc --version | Select-Object -First 1
    Write-Host ""
    Write-Host "下一步：`$env:VULKAN_SDK = '$Dest'  →  跑 build_vulkan.ps1"
} else {
    throw "装完了但找不到 $glslc"
}
