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
    [ValidateSet(0, 1, 2, 3)][int]$LoopPasses = 0,
    [ValidateSet(0, 2, 3)][int]$HotLoopCap = 0,
    [switch]$Long512k,
    [switch]$FastStart,
    [ValidateSet("default", "none", "low", "medium", "high", "xhigh")][string]$ReasoningEffort = "default",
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

$UserSetLoop = $PSBoundParameters.ContainsKey("LoopPasses")
$UserSetBias = $PSBoundParameters.ContainsKey("CacheBias")
$UserSetDense = $PSBoundParameters.ContainsKey("DenseRequant")
$UserSetDefer = $PSBoundParameters.ContainsKey("DeferRank")
$UserSetEffort = $PSBoundParameters.ContainsKey("ReasoningEffort")

switch ($Profile) {
    "fast" {
        if (-not $UserSetBias -and $CacheBias -lt 0.0) { $CacheBias = 0.80 }
        if (-not $UserSetDefer -and $DeferRank -lt 0) { $DeferRank = 2 }
        if (-not $UserSetLoop) { $LoopPasses = 1 }
        if (-not $UserSetDense) { $DenseRequant = "" }
        if (-not $UserSetEffort) { $ReasoningEffort = "low" }
    }
    "smart" {
        if (-not $UserSetBias -and $CacheBias -lt 0.0) { $CacheBias = 0.35 }
        if (-not $UserSetLoop) { $LoopPasses = 2 }
        if (-not $UserSetDense) { $DenseRequant = "q4_k" }
        if (-not $UserSetEffort) { $ReasoningEffort = "medium" }
    }
    "pure" {
        if (-not $UserSetBias -and $CacheBias -lt 0.0) { $CacheBias = 0.0 }
        if (-not $UserSetLoop) { $LoopPasses = 1 }
        if (-not $UserSetDense) { $DenseRequant = "" }
        if (-not $UserSetEffort) { $ReasoningEffort = "low" }
    }
    "deep" {
        if (-not $UserSetBias -and $CacheBias -lt 0.0) { $CacheBias = 0.0 }
        if (-not $UserSetLoop) { $LoopPasses = 2 }
        if (-not $UserSetDense) { $DenseRequant = "" }
        if (-not $UserSetEffort) { $ReasoningEffort = "high" }
    }
    "custom" {
        if ($CacheBias -lt 0.0) { $CacheBias = 0.0 }
        if (-not $UserSetLoop) { $LoopPasses = 1 }
    }
}
if ($LoopPasses -eq 0) { $LoopPasses = 1 }
if ($Long512k) {
    if (-not $PSBoundParameters.ContainsKey("Ctx")) { $Ctx = 524288 }
    if (-not $PSBoundParameters.ContainsKey("DeferRank")) { $DeferRank = 2 }
    if (-not $PSBoundParameters.ContainsKey("Kv")) { $Kv = "nvfp4" }
}

$Root = if ($env:FASTLY_ROOT) {
    $env:FASTLY_ROOT
} elseif (Test-Path (Join-Path (Split-Path -Parent $PSScriptRoot) "bin\strata-poly.exe")) {
    Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
} else {
    Split-Path -Parent $PSScriptRoot
}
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

$VramReserve = if ($Long512k) { 640 } else { 512 }
$ArgsList = @(
    "--model", $Model,
    "--max-context", "$Ctx",
    "--threads", "6",
    "--prompt-batch", "2048",
    "--vram-reserve-mib", "$VramReserve",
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
if ($Long512k) {
    $ArgsList += @("--kv-block-cache", "16384", "--ram-experts-mib", "10240")
} elseif ($FastStart) {
    $ArgsList += @("--ram-experts-mib", "10240")
}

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

$EffectiveLoopCap = if ($HotLoopCap -ge 2) { [Math]::Max($HotLoopCap, $LoopPasses) } elseif ($LoopPasses -ge 2) { $LoopPasses } else { 0 }
if ($EffectiveLoopCap -ge 2) {
    if (-not (Test-Path (Join-Path $LoopDir "loop_adapter_mlx.safetensors"))) {
        throw "Looped-Qwen4 v4 adapter not found: $LoopDir"
    }
    $ArgsList += @("--loop-adapter", $LoopDir, "--loop-passes", "$EffectiveLoopCap", "--loop-active-passes", "$LoopPasses")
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
if ($Long512k) {
    # Verified 520,727-token bundle (blk16k_r10g_cp: pf 1,623.4, ru 68.5, rs 58.0, Q=5/5, 4.33 GiB RAM free).
    # Wave 2 short-ctx flags are kept off on 512K because w2_b08_r10g dropped RU 68.5 -> 51.6 tok/s.
    $EnvMap["STRATA_COLD_POOL"] = "1"
    $EnvMap["STRATA_POLY_IDX_POOL_FP16"] = "1"
    $EnvMap["STRATA_POLY_IDX_POOL_FP16_TC"] = "1"
    $EnvMap["STRATA_POLY_CUDA_KV_COW"] = "0"
    $EnvMap["STRATA_POLY_CUDA_QSA_TOPK_SPLIT"] = "1"
} else {
    # Verified Wave 2 short/interactive bundle (23/24, 110.19 avg / 172.8 max, 0 freezes).
    $EnvMap["STRATA_DRAFT_CACHE_BOOST"] = "2.0"
    $EnvMap["STRATA_POLY_WIDE_MMA_FAST_N2"] = "1"
    $EnvMap["STRATA_POLY_CUDA_DRAFT_CHAIN_GRAPH"] = "1"
    $EnvMap["STRATA_POLY_CUDA_FUSE_SH_GATE_WIDE"] = "1"
    if ($FastStart) {
        # Skips 17.5s 14.4 GiB pinned bounce mirror -> 6.4s warm / 13.2s cold startup + 4+ GiB RAM saved.
        $EnvMap["STRATA_COLD_POOL"] = "1"
    }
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

if ($ReasoningEffort -ne "default") {
    $Cfg["reasoning_effort"] = $ReasoningEffort
}
$CfgPath = Join-Path $Root "scratch\fastly_v6_active_config.json"
$CfgJson = $Cfg | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText($CfgPath, $CfgJson, (New-Object System.Text.UTF8Encoding($false)))

if ($PrintConfigOnly) {
    Write-Host "[FastlyLocalAI v6] Wrote config ($Profile): $CfgPath" -ForegroundColor Green
    exit 0
}

$LoopLabel = if ($HotLoopCap -ge 2) { "HotLoop T=$LoopPasses/$HotLoopCap (0-reload)" } elseif ($LoopPasses -ge 2) { "Looped-Qwen4 T=$LoopPasses" } else { "T=1 (loop off)" }
$EffortLabel = if ($ReasoningEffort -eq "default") { "client" } else { $ReasoningEffort }
$LongLabel = if ($Long512k) { " | 512K Turbo (blkcache=16K, coldpool=10G, fp16-tc)" } else { "" }
$VisLabel = if ($Cfg.Contains("vision")) { "Elastic GPU (idle ${VisionIdleSec}s, max ${VisionMaxTokens} tok, SHM+Preencode)" } else { "Off" }
Write-Host "[FastlyLocalAI v6 | $Profile] Starting Agent-Venus-35BA3B-Heretic-max on http://$BindHost`:$Port/v1$LongLabel" -ForegroundColor Cyan
Write-Host "  Axes: Reasoning=$EffortLabel | Loop=$LoopLabel | Bias=$CacheBias (top-2 pure) | Defer=$DeferRank | Dense=$DenseRequant | KV=$Kv | DFlash2=$(-not $NoDraft) ($Vocab) | Governor=$Governor" -ForegroundColor Green
Write-Host "  Vision=$VisLabel | SSD KV [$CacheName]: $CacheRoot (cap ${SsdCacheGb} GiB NVMe)" -ForegroundColor Green

$env:PYTHONPATH = $TermDir
& python $ServerPy --engine strata --config $CfgPath --host $BindHost --port $Port
