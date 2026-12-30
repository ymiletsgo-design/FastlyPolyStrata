# FastlyLocalAI v6 (FastlyPolyStrata) — One-Command Launcher for Agent-Venus-35BA3B-Heretic-max
#
# Verified on RTX 4060 Ti 8 GB (native sm89-8g-wddm-32g profile) + Ryzen 5 7500F + 31.6 GiB DDR5:
#   -Profile fast   (default): T=1 + bias 0.80 (top-2 pure) -> 111/120 (92.5%) sealed, 119.3 avg / 117.1 med / 197.5 max tok/s, 0 freezes
#   -Profile smart           : Looped-Qwen4 v4 (T=2) + bias 0.35 + dense q4_k -> +25.8% vs V5, 12/12 C++20 on sealed 120
#   -Profile pure            : T=1 + bias 0.0 (100% stock router) -> +13.9..20.2% vs V5, 107/120 (89.2%) sealed
#   -Profile deep            : Looped-Qwen4 v4 (T=2) + bias 0.0 (100% stock loop) -> 14/16 Rust on sealed 120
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
    [double]$PrefillCacheBias = 0.0,
    [switch]$NoGrammar,
    [switch]$UseCvec,
    [int]$VisionIdleSec = 600,
    [int]$VisionMaxTokens = 1024,
    [switch]$NoVision,
    [switch]$NoDraft,
    [switch]$PrintConfigOnly
)

$ErrorActionPreference = "Stop"

switch ($Profile) {
    "fast" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.80 }
        $LoopPasses = 0
        $DenseRequant = ""
    }
    "smart" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.35 }
        $LoopPasses = 2
        if (-not $DenseRequant) { $DenseRequant = "q4_k" }
    }
    "pure" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.0 }
        $LoopPasses = 0
        $DenseRequant = ""
    }
    "deep" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.0 }
        $LoopPasses = 2
        $DenseRequant = ""
    }
    "custom" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.0 }
    }
}

$Root = if ($env:FASTLY_ROOT) { $env:FASTLY_ROOT } else { Split-Path -Parent $PSScriptRoot }
$V6Root = Join-Path $Root "scratch\fastly_polystrata_v5"
$BinDir = Join-Path $V6Root "bin"
$Exe = Join-Path $BinDir "strata-poly.exe"
$VisionExe = Join-Path $BinDir "strata-vision.exe"
$Prof = Join-Path $BinDir "qwen4exp-40x256.prof"
$TermDir = Join-Path $V6Root "terminal"
$ServerPy = Join-Path $TermDir "serve\server.py"

$ModelDir = Join-Path $Root "scratch\models\agent_venus_heretic_max"
$Model = Join-Path $ModelDir "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
$Mmproj = Join-Path $ModelDir "mmproj-Agent-Venus-35BA3B-Heretic-max-f16.gguf"
$TokDir = Join-Path $ModelDir "tokenizer"
$Dflash2Dir = Join-Path $Root "scratch\models\dflash2_qwen4"
$LoopDir = Join-Path $Root "scratch\models\looped_qwen4_v4_t3"
$CvecFile = Join-Path $Root "scratch\models\venus_cvec\vectors\venus-cvec-v2-pca.gguf"
$CudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"

if (-not (Test-Path $Exe)) { throw "FastlyPolyStrata v6 binary not found: $Exe" }
if (-not (Test-Path $Model)) { throw "Agent-Venus model not found: $Model" }
if (-not (Test-Path $TokDir)) { throw "Tokenizer dir not found: $TokDir" }

# Hot-swappable SSD KV workspace on NVMe
$CacheRoot = Join-Path $Root "scratch\ssd_kv_cache_v6\$CacheName"
if ($ClearCache -and (Test-Path $CacheRoot)) {
    Remove-Item $CacheRoot -Recurse -Force
    Write-Host "[FastlyLocalAI v6] Cleared SSD KV cache: $CacheRoot" -ForegroundColor Yellow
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

if ($Kv -eq "nvfp4") { $ArgsList += "--hc-fp8" }
if (Test-Path $Prof) { $ArgsList += @("--expert-profile", $Prof) }
if ($CacheBias -gt 0.0) { $ArgsList += @("--cache-bias-from-rank", "2", "--cache-bias", "$CacheBias") }
if ($PrefillCacheBias -gt 0.0) { $ArgsList += @("--prefill-cache-bias", "$PrefillCacheBias", "--prefill-cache-bias-max", "4096") }
if ($DeferRank -ge 0) { $ArgsList += @("--defer-rank", "$DeferRank") }
if ($DenseRequant) { $ArgsList += @("--dense-requant", $DenseRequant) }
if ($NoGrammar) { $ArgsList += "--no-grammar" }

if (-not $NoDraft -and (Test-Path (Join-Path $Dflash2Dir "model.safetensors"))) {
    $ArgsList += @("--dflash2", $Dflash2Dir, "--draft-head-q4", "--draft-screen")
    if (-not $NoConfCut) { $ArgsList += @("--dflash2-conf-cut", "auto") }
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
    if ($LoopCdHidden -gt 0.0) { $ArgsList += @("--loopcd-hidden", "$LoopCdHidden") }
}

if ($UseCvec -and (Test-Path $CvecFile)) {
    $ArgsList += @("--control-vector", "$CvecFile@1.0")
}

$EnvMap = [ordered]@{
    "FASTLY_GOVERNOR" = $Governor
    "STRATA_VIT_CUDA_FAST" = "1"
    "STRATA_VISION_CUDA_ELASTIC_BUDGET" = "1"
    "STRATA_VISION_CUDA_FAST_HANDOFF" = "1"
    "STRATA_VISION_SHM" = "1"
    "STRATA_VISION_PREENCODE" = "1"
    "STRATA_VISION_CONCURRENT_ENCODE" = "1"
    "STRATA_SLO_LOG" = "1"
}

$Cfg = [ordered]@{
    "exe" = $Exe
    "args" = $ArgsList
    "cwd" = $TermDir
    "tokenizer" = $TokDir
    "model_name" = "agent-venus-35ba3b-heretic-max"
    "display_name" = "FastlyLocalAI v6 ($Profile) · Agent-Venus-35BA3B-Heretic-max"
    "log" = (Join-Path $Root "scratch\fastly_v6_server.log")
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

$CfgPath = Join-Path $Root "scratch\fastly_v6_active_config.json"
$Cfg | ConvertTo-Json -Depth 6 | Set-Content -Path $CfgPath -Encoding UTF8

if ($PrintConfigOnly) {
    Write-Host "[FastlyLocalAI v6] Wrote config ($Profile): $CfgPath" -ForegroundColor Green
    exit 0
}

$LoopLabel = if ($LoopPasses -ge 2) { "Looped-Qwen4 T=$LoopPasses" } else { "T=1" }
$VisLabel = if ($Cfg.Contains("vision")) { "Elastic GPU (idle ${VisionIdleSec}s, max ${VisionMaxTokens} tok, SHM+Preencode)" } else { "Off" }
Write-Host "[FastlyLocalAI v6 | $Profile] Starting Agent-Venus-35BA3B-Heretic-max on http://$BindHost`:$Port/v1" -ForegroundColor Cyan
Write-Host "  Tier=sm89-8g-wddm-32g | Bias=$CacheBias (top-2 pure) | Defer=$DeferRank | Dense=$DenseRequant | $LoopLabel | KV=$Kv | DFlash2=$(-not $NoDraft) ($Vocab) | Governor=$Governor" -ForegroundColor Green
Write-Host "  Vision=$VisLabel | SSD KV [$CacheName]: $CacheRoot (cap ${SsdCacheGb} GiB NVMe)" -ForegroundColor Green

$env:PYTHONPATH = $TermDir
& python $ServerPy --engine strata --config $CfgPath --host $BindHost --port $Port
