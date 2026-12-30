# UPSTREAM_FIRST_V6 — Живой срез всех апстримов (30.12.2026)


## PolyStrata (`simplexai-labs/PolyStrata`) · последний релиз: `v0.2.20-poly.18` (2026-12-24)

- `f64d850` (2026-12-30): [Engine] poly/muse: wire opt-in Ada sm_89 native NVFP4 W4A16 TC dense path and DFlash2 head (#1569)
- `5705afe` (2026-12-30): [Engine] add Q5_K gate+up kernel to moe_kquant_tc and hook resident moe_rows (#1567)
- `e3a5142` (2026-12-30): [Engine] Guard host SIMD and __builtin_cpu_init in ple_dequant_simd.cpp for SYCL device pass (#1568)
- `87882e3` (2026-12-30): [Engine] Graduate CUDA sm121-gb10-128g-uma Qwen4 0-env tier defaults (#1564)
- `7613fd4` (2026-12-30): [Engine] Auto-promote full-fit persistent host mirror on sm120-8g-wddm-32g (#1565)
- `12821e9` (2026-12-30): [Engine] Speed up CUDA/HIP release packaging (SM arch narrowing, parallel gzip, vision/ccache pipeline) (#1558)
- `42d240c` (2026-12-30): [Other] packaging: add Linux/Windows self-contained bundles, unified manifests, and fix macOS notary-log JSON parsing (#1562)
- `1217bfa` (2026-12-30): [Engine] Graduate CUDA sm89-16g-wddm-32g partial-cache defaults (#1563)

## Strata (`Niko1221/Strata`) · последний релиз: `v0.2.46` (2026-12-29)

- `60ae5d1` (2026-12-29): docker: copy hip_runtime_check.py alongside package_engine.py in verify stage
- `d339af1` (2026-12-29): release: bump versions and manifest to v0.2.46 (engine/control 0.1.98)
- `3f73afd` (2026-12-29): engine(native_dense): tolerate stale per-shard split.tensors.count when total matches shard 0 (#12271)
- `d0bee5f` (2026-12-29): app: fix Glimmer drafting, context save/apply, Alt+Tab focus, missing-drive delete, and POSIX EPERM wording
- `4e06682` (2026-12-29): tests(terminal): add H4 P0/P1 hotfix regression suite and update Dynamic v3.5 pin assertions
- `d78904b` (2026-12-29): control/setup: fix Qwen4 split header guard, Dynamic v3.5 pins, Glimmer default drafter, nested path unwind, and context_flags (#12271, #122
- `638ef46` (2026-12-29): control/serve: add GPU runtime init probe, crash classification, first-start N8 rollback for all shapes, and dynamic vision resolution (#122
- `617004d` (2026-12-29): metal: instantiate missing wide GEMV / prompt kernels and guard Metal 4 v6tg (#12246, #12259)

## RustingStrata (`RustingStudio/RustingStrata`) · последний релиз: `v1.9.1` (2026-12-27)

- `d4874de` (2026-12-30): Show how to build v1.9.1 before the first GHCR image (#677)
- `ff4153b` (2026-12-30): Isolate progress counters and keep the exact failed-prefill assertion
- `5ab71ad` (2026-12-30): Keep disk rows uncached by default and test two-way eviction
- `ef48a87` (2026-12-30): Merge #682 Bounded row cache for disk-backed PLE
- `d837635` (2026-12-30): Keep the Metal scan fallback in sync with the Nemo ring scratch argument
- `677e1c6` (2026-12-30): Pin paged storage after load, cover fallback kernels and keep NVIDIA FP8 reduction order
- `a642e97` (2026-12-30): Integrate the independent Nemo diagnostics and startup fixes from #700
- `25b1d52` (2026-12-30): Keep contiguous KV on Metal and rebuild paged Vulkan fallback shaders

## llama.cpp (`ggml-org/llama.cpp`) · последний релиз: `b13815` (2026-12-30)

- `2f90a7a` (2026-12-30): ci : build the OpenCL backend without the Adreno kernels (#36254)
- `1e03720` (2026-12-30): quantize : advance layer counters for manual tensor-type overrides (#35196)
- `c3c7c8e` (2026-12-30): vulkan : fix quantize_q8_1 for subgroup sizes below 8 (#35980)
- `f72d445` (2026-12-30): metal : fix tensor metallib build with `GGML_METAL_MACOSX_VERSION_MIN` (#35427) (#35433)
- `02ee8be` (2026-12-30): sycl: include block_q4_0 in fg_reorder_layout (#35569)
- `2fead03` (2026-12-30): HIP: classify gfx1011 as RDNA1 (#36072)
- `68ce801` (2026-12-30): vulkan : use 2 rows for multi-column K-quant MMVQ on Intel Xe2 Mesa (#35836)
- `6f307ed` (2026-12-30): requirements : require protobuf 7.36.1 for sentencepiece 0.2.3 (#36224)

## ik_llama.cpp (`ikawrakow/ik_llama.cpp`) · последний релиз: `t0002` (2025-07-22)

- `9bf1721` (2026-12-30): server: do not split embedding prompts between ubatches (#3405)
- `73641e3` (2026-12-30): llama: pooled embeddings of a sequence whose id is larger than the number of tokens (#3404)
- `1a7df2c` (2026-12-30): chat: return string tool-call arguments unchanged (#3403)
- `1c21bef` (2026-12-30): iqk: fix the row count in iqk_quantize_any (#3402)
- `bddd834` (2026-12-30): Use broadcasts to load right operand in AVX2 GEMM (#3397)
- `c5b6ef3` (2026-12-30): iqk: add on-the-fly Q2_0 -> Q8_0_R8 repack for prefill (nrc_y >= 32) (#3400)
- `173b0b3` (2026-12-30): server: validate request field types and ranges, never let a bad fiel… (#3360)
- `0e7939a` (2026-12-29): common : check for missing value of -ctkd and -ctvd (#3395)

## MFlashKV (`MiniMax-AI/MFlashKV`) · последний релиз: `-` (-)

- `2f06a7a` (2026-12-30): Merge pull request #54 from taking-lying-flat/fix/prepare-link-qid
- `7dcf252` (2026-12-30): Preserve the QID for in-place prepare_link calls on CUDA and HIP
- `783ca52` (2026-12-29): Merge pull request #22 from taking-lying-flat/fix/hbm-runtime-depth
- `1d62b6e` (2026-12-29): Merge pull request #49 from asmit-gupta/fix/reuse-local-qid
- `9b4df78` (2026-12-29): Merge main and preserve Shared mappings with per-QID HBM layouts
- `a2e98ed` (2026-12-29): Track per-controller queue counts across Local DRAM resets
- `d43ff5c` (2026-12-29): Merge main after the CUDA submission and GPU API updates
- `2df1e75` (2026-12-29): Merge pull request #46 from SaladDay/perf/cuda-local-submit

## NOCA (`NVIDIA/NOCA`) · последний релиз: `v0.0.2` (2026-12-23)

- `647b9ba` (2026-12-29): Merge pull request #225 from NVIDIA/fix/oversized-responses-150-200
- `897768d` (2026-12-29): Merge pull request #226 from NVIDIA/fix/agent-tool-arguments-112-213-211
- `81e1fd1` (2026-12-29): Merge main into #225 and refresh the combined terminal README hash
- `20542b5` (2026-12-29): Merge pull request #224 from NVIDIA/fix/mcp-localhost-case-210
- `9a9475c` (2026-12-29): Merge pull request #221 from NVIDIA/fix/browser-rejections-120
- `bac4ea8` (2026-12-29): Merge pull request #127 from NVIDIA/codex/controller-listeners-and-agent-maintenance
- `08333cf` (2026-12-29): fix(controllers): match macOS health targets to the listener address family
- `7bd1746` (2026-12-29): fix(planner): reject duplicate JSON keys before proposal validation

## Looped-Qwen4 (`sliderforthewin/Looped-Qwen4-35B-A3B`) · последний релиз: `-` (-)

- *(недоступно через gh api)*

## SenseNova-Loop (`OpenSenseNova/SenseNova-Loop`) · последний релиз: `-` (-)

- `a963b79` (2026-12-02): Merge pull request #11 from zihaomu/docs/rocm-loop-quickstart
- `d33e40e` (2026-12-02): docs: add AMD ROCm quick start for SenseNova-Loop
- `e19d541` (2026-11-18): docs: add model weight downloads
- `8408484` (2026-11-18): docs: link the ModelScope release
- `fc03e0f` (2026-11-18): Merge pull request #4 from OpenSenseNova/mtp
- `0d07e6d` (2026-11-18): fix: load standalone MTP weights alongside model shards
- `dbc82ee` (2026-11-18): feat: add native MTP speculative decoding for Loop inference
- `6dbe64d` (2026-11-18): Merge pull request #3 from OpenSenseNova/sensenova_loop

## KTransformers (`kvcache-ai/ktransformers`) · последний релиз: `v0.7.3` (2026-12-22)

- `5494e56` (2026-12-30): [feat](kt-kernel): add Intel XPU backend with a SYCL/Level Zero stream bridge (#2251)
- `ae67a6b` (2026-12-22): [chore](release): prepare KTransformers v0.7.3 (#2370)
- `644797d` (2026-12-21): [feat](kt-kernel): compose Qwen4 shared and routed experts (#2335)
- `b140cfe` (2026-12-21): [feat](kt-kernel): enable on-demand GPU experts by default for full SFT (#2365)
- `e650a4e` (2026-12-21): [fix](kt-kernel): use AMX-BF16 for full block-FP8 expert tiles (#2364)
- `f5ffd94` (2026-12-19): [feat](kt-kernel): add opt-in Intel NPU prefill for packed VNNI and XMX (#2346)
- `2598670` (2026-12-17): [feat](kt-kernel): add single-copy packed full-weight storage for AMXBF16 SFT (#2349)
- `9247536` (2026-12-16): [docs]: sync the KTransformers-FineTune PDF and citations with arXiv v2 (#2345)

## FlashInfer (`flashinfer-ai/flashinfer`) · последний релиз: `v0.7.8.post1` (2026-12-29)

- `b10a762` (2026-12-30): fix(gemm): order the TMEM accumulator hand-offs of the CuTe DSL dense block-scaled GEMMs (SM100, SM107) (#10635)
- `18be227` (2026-12-30): test: merge the PDL test helpers and skip late_store tests when launches do not overlap (#11522)
- `cc8fce0` (2026-12-30): test(attention): cover SM10x auto backend transitions (#11499)
- `ffc395d` (2026-12-30): fix: do not signal unfinished experts in masked grouped GEMM when the store counter wraps (#11374)
- `ef994fb` (2026-12-30): fix(prims_ts): keep non-writer CTAs out of the dense GEMM's TMA->UMMA empty barriers (#11276)
- `55b3cc1` (2026-12-30): feat(jit-cache): ship mm_fp4 CuTe-DSL kernels in the sm107a jit-cache provider (#11073)
- `d23cb5c` (2026-12-30): fix(gemm): accept only prepared SM100 cute-dsl block scales (#11295)
- `b6ab5ff` (2026-12-30): test: measure Cake FP8 allocations inside CUDA graph capture (#11248)

## vLLM (`vllm-project/vllm`) · последний релиз: `v0.36.0` (2026-12-25)

- `4cbb096` (2026-12-30): [Bugfix][KV Offload][P2P] Settle stopped transfers during partial abort drain (#78408)
- `110693d` (2026-12-30): [KV Offload] Skip CPU pins when the full prompt cannot fit (#77287)
- `b3b65f4` (2026-12-30): [Test][KV Offload] Verify LHBNC reloads from the filesystem tier after restart (#78843)
- `2e6662f` (2026-12-30): [Perf][KV Offload] Reduce CPU overhead on scheduler store and completion paths (#77818)
- `62fa3d3` (2026-12-30): [XPU][SpecDecode] Enable DFlash2 Triton grouped_conv and score_edges kernels on XPU (#72147)
- `bbf66cf` (2026-12-30): [Bugfix][CPU] Handle constant and nearly constant rows in dynamic INT8 quantization (#75633)
- `997b502` (2026-12-30): [Perf][DSv4.1] Run the latency_specialized decode on B200 (SM100) (#76573)
- `b773ea2` (2026-12-30): [Bugfix][KV Connector][Mooncake] Fix release-only pull timeouts and failed_recvs (#77859)

## SGLang (`sgl-project/sglang`) · последний релиз: `v1.0.1` (2026-12-22)

- `ca9dc55` (2026-12-30): [Fix] dcp: fix prefix selection for mixed-batch rows (#52139)
- `91a8556` (2026-12-30): [Feat] diffusion: Spill fused and reordered weights to files on discrete hosts that cannot hold the checkpoint (#60633)
- `4979d47` (2026-12-30): [Fix] diffusion/lora: Avoid extra host copies when restoring resident weights (#52585)
- `4910787` (2026-12-30): [Fix] diffusion/ming-image: Honor the encoder parallel policy (#59479)
- `a3411f5` (2026-12-30): [Perf] diffusion/ltx2-vae: Fix use_slicing zip bug, defer Upsampler3d residual, and fuse AdaLN norm+SiLU (#63070)
- `51a9598` (2026-12-30): [Fix] diffusion: honor selected GPU IDs during early peer initialization (#56345)
- `fa65955` (2026-12-30): [Perf] attention: Reduce SM80 register spills in Triton extend attention with score_mod (#61868)
- `4adb525` (2026-12-30): [Fix] llama4: Bound the RoPE table by the served context length (#63191)

## PolyStrata — свежие закрытые/слитые PR

- `#1230` (2026-12-30, merged=False): [Engine] poly: add RAII JoinGuard in Nemochonk::moe_ffn and harden session SAVE/RESTORE file I/O
- `#1569` (2026-12-30, merged=True): [Engine] poly/muse: wire opt-in Ada sm_89 native NVFP4 W4A16 TC dense path and DFlash2 head
- `#1567` (2026-12-30, merged=True): [Engine] Add Q5_K gate+up kernel to moe_kquant_tc and hook resident Engine::moe_rows
- `#1568` (2026-12-30, merged=True): [Engine] Guard host SIMD in ple_dequant_simd.cpp for SYCL device pass
- `#1564` (2026-12-30, merged=True): [Engine] Graduate CUDA sm121-gb10-128g-uma Qwen4 0-env tier defaults
- `#1565` (2026-12-30, merged=True): [Engine] Auto-promote full-fit persistent host mirror on sm120-8g-wddm-32g
- `#1558` (2026-12-30, merged=True): [Engine] Speed up CUDA/HIP release packaging (SM arch narrowing, parallel gzip, vision/ccache pipeline)
- `#1562` (2026-12-30, merged=True): [Other] packaging: add Linux/Windows self-contained bundles, unified manifests, and fix macOS notary-log JSON parsing
- `#1563` (2026-12-30, merged=True): [Engine] Graduate CUDA sm89-16g-wddm-32g partial-cache defaults
- `#1560` (2026-12-30, merged=True): [Engine] Add opt-in Apple10 Metal Tree16 speculative verify and <C>:<R> batch DF2 for MuseGlimmer
- `#1559` (2026-12-30, merged=True): [Engine] add Ada sm_89 native NVFP4 W4A16 TC kernels and sm89 resident defaults
- `#1557` (2026-12-30, merged=True): [Engine] Add Apple10 Metal IQ4_XS and Q2_K MoE kernels and NEON Q2_K SME dequant
- `#1553` (2026-12-30, merged=True): [Engine] CUDA sm120 L2-tiled GR prefill (WS-TMA hc_down) and vectorized GDN output norm
- `#1556` (2026-12-30, merged=True): [Engine] CUDA: add opt-in sm_121a GB10 kernels, Linux UMA eviction hardening, and 1-step batch-MTP R64/GDN-RO
- `#1555` (2026-12-30, merged=True): [Engine] Unfreeze Metal BCO multi-wave coexistence with cold prefix split and enable apple10-m5-16g default
