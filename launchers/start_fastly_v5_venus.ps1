# FastlyLocalAI v5 (FastlyPolyStrata) — One-Command Launcher for Agent-Venus-35BA3B-Heretic-max
#
# Verified presets on RTX 4060 Ti 8 GB (sm_89) + Ryzen 5 7500F + 31.6 GiB DDR5 (0 Windows freezes, 0/3 refusals, 0 CJK):
#   -Profile fast   (default): T=1 + bias 0.80 (top-2 untouched) -> 19/20 (95%), 113.9 avg / 112.8 med / 147.0 max tok/s
#   -Profile smart           : Looped-Qwen4 v4 (T=2) + bias 0.35 + dense q4_k -> 19/20 (95%, 5/5 Python!), 73.6 avg / 94.2 max tok/s
#   -Profile pure            : T=1 + bias 0.0 (100% stock router) -> 16/20 (80%), 69.7 avg / 96.5 max tok/s
#   -Profile deep            : Looped-Qwen4 v4 (T=2) + bias 0.0 (100% stock loop) -> 19/20 (95%), 53.0 avg / 78.4 max tok/s
param(
    [ValidateSet("fast", "smart", "pure", "deep", "custom")][string]$Profile = "fast",
    [int]$Port = 18241,
    [string]$BindHost = "127.0.0.1",
    [int]$Ctx = 65536,
    [ValidateSet("nvfp4", "q4_0", "q8_0")][string]$Kv = "nvfp4",
    [ValidateRange(1, 8)][int]$Window = 8,
    [ValidateSet("auto", "balanced", "performance", "eco")][string]$Governor = "auto",
    [string]$CacheName = "default",
    [int]$SsdCacheGb = 32,
    [int]$ConvRamMib = 256,
    [switch]$ClearCache,
    [ValidateSet("en", "cyrillic", "full")][string]$Vocab = "cyrillic",
    [switch]$NoConfCut,
    [ValidateSet("f32", "fp16", "bf16")][string]$SnapDtype = "bf16",
    [int]$ExpertSwaps = 32,
    [int]$DeferRank = -1,
    [string]$DenseRequant = "",
    [ValidateSet(0, 2, 3)][int]$LoopPasses = 0,
    [double]$LoopCdHidden = 0.0,
    [double]$CacheBias = -1.0,
    [switch]$ColdLut,
    [switch]$UseCvec,
    [int]$VisionIdleSec = 45,
    [int]$VisionMaxTokens = 2048,
    [switch]$NoVision,
    [switch]$NoDraft,
    [switch]$PrintConfigOnly
)

$ErrorActionPreference = "Stop"

# Apply verified preset values unless overridden with -Profile custom
switch ($Profile) {
    "fast" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.80 }
        $LoopPasses = 0
        $DenseRequant = ""
        $DeferRank = -1
    }
    "smart" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.35 }
        $LoopPasses = 2
        if (-not $DenseRequant) { $DenseRequant = "q4_k" }
        $DeferRank = -1
    }
    "pure" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.0 }
        $LoopPasses = 0
        $DenseRequant = ""
        $DeferRank = -1
    }
    "deep" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.0 }
        $LoopPasses = 2
        $DenseRequant = ""
        $DeferRank = -1
    }
    "custom" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.0 }
    }
}

$Root = if ($env:FASTLY_ROOT) { $env:FASTLY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$V5Root = Join-Path $Root "scratch\fastly_polystrata_v5"
$BinDir = Join-Path $V5Root "bin"
$Exe = Join-Path $BinDir "strata-poly.exe"
$VisionExe = Join-Path $BinDir "strata-vision.exe"
$Prof = Join-Path $BinDir "qwen4exp-40x256.prof"
$TermDir = Join-Path $V5Root "terminal"
$ServerPy = Join-Path $TermDir "serve\server.py"

$ModelDir = Join-Path $Root "scratch\models\agent_venus_heretic_max"
$Model = Join-Path $ModelDir "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
$Mmproj = Join-Path $ModelDir "mmproj-Agent-Venus-35BA3B-Heretic-max-f16.gguf"
$TokDir = Join-Path $ModelDir "tokenizer"
$Dflash2Dir = Join-Path $Root "scratch\models\dflash2_qwen4"
$LoopDir = Join-Path $Root "scratch\models\looped_qwen4_v4_t3"
$CvecFile = Join-Path $Root "scratch\models\venus_cvec\vectors\venus-cvec-v2-pca.gguf"
$CudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"

if (-not (Test-Path $Exe)) { throw "FastlyPolyStrata v5 binary not found: $Exe" }
if (-not (Test-Path $Model)) { throw "Agent-Venus model not found: $Model" }
if (-not (Test-Path $TokDir)) { throw "Tokenizer dir not found: $TokDir" }

# Hot-swappable SSD KV workspace (all sessions, pins, shared prefixes live cleanly on NVMe)
$CacheRoot = Join-Path $Root "scratch\ssd_kv_cache_v5\$CacheName"
if ($ClearCache -and (Test-Path $CacheRoot)) {
    Remove-Item $CacheRoot -Recurse -Force
    Write-Host "[FastlyLocalAI v5] Cleared SSD KV cache: $CacheRoot" -ForegroundColor Yellow
}
$ConvDiskDir = Join-Path $CacheRoot "conv"
$PinDir = Join-Path $CacheRoot "pins"
$SharedDir = Join-Path $CacheRoot "shared"
New-Item -ItemType Directory -Force -Path $ConvDiskDir, $PinDir, $SharedDir | Out-Null

$ArgsList = @(
    "--model", $Model,
    "--max-context", "$Ctx",
    "--threads", "6",
    "--prompt-batch", "2048",
    "--vram-reserve-mib", "512",
    "--vram-pool",
    "--ple-direct",
    "--kv", $Kv,
    "--window", "$Window",
    "--snap-dtype", $SnapDtype,
    "--expert-swaps", "$ExpertSwaps",
    "--conversation-cache-mib", "$ConvRamMib",
    "--conversation-cache-disk-dir", $ConvDiskDir,
    "--conversation-cache-disk-mib", "$($SsdCacheGb * 1024)",
    "--conversation-cache-disk-queue-mib", "512",
    "--conversation-cache-disk-min-tokens", "256"
)

if ($Kv -eq "nvfp4") {
    $ArgsList += "--hc-fp8"
}
if (Test-Path $Prof) {
    $ArgsList += @("--expert-profile", $Prof)
}
if ($ColdLut) {
    $ArgsList += @("--cold-lut", "--cold-lut-cache", "off", "--ram-experts-mib", "11264")
}
if ($CacheBias -gt 0.0) {
    $ArgsList += @("--cache-bias-from-rank", "2", "--cache-bias", "$CacheBias", "--tail-renorm")
}
if ($DeferRank -ge 0) {
    $ArgsList += @("--defer-rank", "$DeferRank")
}
if ($DenseRequant) {
    $ArgsList += @("--dense-requant", $DenseRequant)
}

if (-not $NoDraft -and (Test-Path (Join-Path $Dflash2Dir "model.safetensors"))) {
    $ArgsList += @("--dflash2", $Dflash2Dir, "--draft-head-q4", "--draft-screen")
    if (-not $NoConfCut) {
        $ArgsList += @("--dflash2-conf-cut", "auto")
    }
    if ($Vocab -eq "en") {
        $VFile = Join-Path $TermDir "data\draft_vocab.bin"
        if (Test-Path $VFile) { $ArgsList += @("--draft-vocab-file", $VFile) }
    } elseif ($Vocab -eq "cyrillic") {
        $VFile = Join-Path $TermDir "data\draft_vocab_cyrillic.bin"
        if (Test-Path $VFile) { $ArgsList += @("--draft-vocab-file", $VFile) }
    }
}

if ($LoopPasses -ge 2) {
    if (-not (Test-Path (Join-Path $LoopDir "loop_adapter_mlx.safetensors"))) {
        throw "Looped-Qwen4 v4 adapter not found: $LoopDir"
    }
    $ArgsList += @("--loop-adapter", $LoopDir, "--loop-passes", "$LoopPasses")
    if ($LoopCdHidden -gt 0.0) {
        $ArgsList += @("--loopcd-hidden", "$LoopCdHidden")
    }
}

if ($UseCvec -and (Test-Path $CvecFile)) {
    $ArgsList += @("--control-vector", "$CvecFile@1.0")
}

$EnvMap = [ordered]@{
    "FASTLY_GOVERNOR" = $Governor
    "STRATA_VIT_CUDA_FAST" = "1"
    "STRATA_VISION_CUDA_ELASTIC_BUDGET" = "1"
    "STRATA_VISION_CUDA_FAST_HANDOFF" = "1"
    "STRATA_SLO_LOG" = "1"
}

$Cfg = [ordered]@{
    "exe" = $Exe
    "args" = $ArgsList
    "cwd" = $TermDir
    "tokenizer" = $TokDir
    "model_name" = "agent-venus-35ba3b-heretic-max"
    "display_name" = "FastlyLocalAI v5 ($Profile) · Agent-Venus-35BA3B-Heretic-max"
    "log" = (Join-Path $Root "scratch\fastly_v5_server.log")
    "lib_dirs" = @($CudaBin)
    "host" = $BindHost
    "port" = $Port
    "open_browser" = $false
    "tool_call_recovery" = $true
    "radix_prefix" = $true
    "pin_dir" = $PinDir
    "pin_cache_mib" = 128
    "shared_prefix_dir" = $SharedDir
    "shared_prefix_mib" = 256
    "env" = $EnvMap
}

if (-not $NoVision -and (Test-Path $VisionExe) -and (Test-Path $Mmproj)) {
    $Cfg["vision"] = [ordered]@{
        "exe" = $VisionExe
        "mmproj" = $Mmproj
        "model" = $Model
        "gpu" = $true
        "elastic" = $true
        "elastic_idle_s" = $VisionIdleSec
        "fast_warmup" = $true
        "max_tokens" = $VisionMaxTokens
    }
}

$CfgPath = Join-Path $Root "scratch\fastly_v5_active_config.json"
$Cfg | ConvertTo-Json -Depth 6 | Set-Content -Path $CfgPath -Encoding UTF8

if ($PrintConfigOnly) {
    Write-Host "[FastlyLocalAI v5] Wrote config ($Profile): $CfgPath" -ForegroundColor Green
    exit 0
}

$LoopLabel = if ($LoopPasses -ge 2) { "Looped-Qwen4 T=$LoopPasses" } else { "T=1" }
$VisLabel = if ($Cfg.Contains("vision")) { "Elastic GPU 0.49s" } else { "Off" }
Write-Host "[FastlyLocalAI v5 | $Profile] Starting Agent-Venus-35BA3B-Heretic-max on http://$BindHost`:$Port/v1" -ForegroundColor Cyan
Write-Host "  Bias=$CacheBias (top-2 pure) | Dense=$DenseRequant | $LoopLabel | KV=$Kv | DFlash2=$(-not $NoDraft) ($Vocab) | Vision=$VisLabel | Governor=$Governor" -ForegroundColor Green
Write-Host "  SSD KV Cache [$CacheName]: $CacheRoot (cap ${SsdCacheGb} GiB NVMe, ${ConvRamMib} MiB RAM)" -ForegroundColor Green

$env:PYTHONPATH = $TermDir
& python $ServerPy --engine strata --config $CfgPath --host $BindHost --port $Port
