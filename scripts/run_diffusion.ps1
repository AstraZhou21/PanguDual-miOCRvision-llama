<#
.SYNOPSIS
  启动盘古扩散服务（完全独立，不需要 Python 代理）

.DESCRIPTION
  这一个 exe 自己就是完整的 OpenAI 兼容服务：
    - 模型加载 / 块扩散推理
    - HTTP 接口（/health、/v1/models、/v1/chat/completions）
    - 工具调用（read_file / write_file / list_dir）
    - 图片 OCR（调外部 llama-server:8091，没起就降级成占位文本）
    - 空闲自动退出（DIFFUSION_IDLE_SECONDS）

.PARAMETER Exe
  llama-diffusion-cli.exe 路径，默认从项目 build-vulkan 里找

.PARAMETER Model
  pangu-diffusion-Q4_K_M.gguf 路径

.PARAMETER Port
  监听端口，默认 8092

.PARAMETER Ctx
  上下文长度，默认 32768（盘古原生上限）

.PARAMETER IdleSeconds
  空闲多少秒后退出，0 = 常驻不退出

.EXAMPLE
  .\run_diffusion.ps1
  .\run_diffusion.ps1 -IdleSeconds 300
#>
param(
    [string]$Exe = "",
    [string]$Model = "",
    [int]$Port = 8092,
    [int]$Ctx = 32768,
    [int]$IdleSeconds = 0
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")

function Find-First([string[]]$cands, [string]$what) {
    foreach ($c in $cands) {
        if ($c -and (Test-Path $c)) { return (Resolve-Path $c).Path }
    }
    throw "找不到$what，试过：`n  " + ($cands -join "`n  ")
}

if (-not $Exe) {
    $Exe = Find-First @(
        (Join-Path $root "build-vulkan\bin\llama-diffusion-cli.exe"),
        (Join-Path $root "build-cpu\bin\llama-diffusion-cli.exe"),
        (Join-Path $root "build\bin\llama-diffusion-cli.exe"),
        $env:PANGU_EXE
    ) "llama-diffusion-cli.exe（先跑 scripts\build_vulkan.ps1）"
}

if (-not $Model) {
    $Model = Find-First @(
        (Join-Path $root "models\gguf\pangu-diffusion-Q4_K_M.gguf"),
        (Join-Path $root "models\gguf\pangu-diffusion-q4km.gguf"),
        $env:PANGU_MODEL
    ) "盘古 GGUF（先跑 scripts\download_models.py）"
}

# 已经有实例在跑就先停掉
$running = Get-Process llama-diffusion-cli -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "已有实例在跑（PID $($running.Id -join ',')），先停掉" -ForegroundColor Yellow
    $running | ForEach-Object { try { $_.Kill() } catch {} }
    Start-Sleep -Seconds 2
}

$args = @(
    "-m", $Model,
    "-c", "$Ctx",
    "-p", "x",
    "-b", "16384",
    "--diffusion-block-length", "32",
    "--diffusion-small-block", "8",
    "--diffusion-confidence-threshold", "0.9",
    "-ngl", "99",
    "--temp", "0",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--diffusion-http", "$Port"
)

# 让别的引擎（例如 8765 上的 9B 自回归）先卸载，8 GB 卡放不下两个模型。
if (-not $env:PANGU_UNLOAD_URL) {
    $env:PANGU_UNLOAD_URL = "http://127.0.0.1:8765/v1/unload"
}

$logDir = Join-Path $root "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
$errLog = Join-Path $logDir "diffusion.err"

if ($IdleSeconds -gt 0) {
    $env:DIFFUSION_IDLE_SECONDS = "$IdleSeconds"
}

Write-Host "启动：$Exe" -ForegroundColor Cyan
Write-Host "模型：$Model"
Write-Host "端口：$Port   上下文：$Ctx   空闲退出：$(if($IdleSeconds -gt 0){"${IdleSeconds}s"}else{'关闭'})"

$proc = Start-Process -FilePath $Exe -ArgumentList $args -WindowStyle Hidden -PassThru `
    -RedirectStandardError $errLog

# 等就绪
$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 2
    if ($proc.HasExited) {
        Write-Host "进程退出了，看日志：$errLog" -ForegroundColor Red
        Get-Content $errLog -Tail 20
        exit 1
    }
    try {
        $r = Invoke-WebRequest "http://127.0.0.1:$Port/health" -TimeoutSec 3 -UseBasicParsing
        if ($r.StatusCode -eq 200) {
            $ready = $true
            Write-Host "就绪（$((($i+1)*2)) 秒）：$($r.Content)" -ForegroundColor Green
            break
        }
    } catch { }
}

if (-not $ready) {
    Write-Host "等了 180 秒还没就绪，看日志：$errLog" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "端点：" -ForegroundColor Cyan
Write-Host "  http://127.0.0.1:$Port/v1/chat/completions"
Write-Host "  http://127.0.0.1:$Port/v1/models"
Write-Host ""
Write-Host "Cherry 里这样配：" -ForegroundColor Cyan
Write-Host "  Provider: OpenAI 兼容"
Write-Host "  Base URL: http://127.0.0.1:$Port/v1"
Write-Host "  Model:    pangu-diffusion-7b"
Write-Host "  能力：function_calling + vision"
Write-Host ""
Write-Host "PID $($proc.Id)，日志 $errLog"
