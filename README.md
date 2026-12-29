# nvcodec-qwen4

Standalone, zero-dependency C/CUDA + **4K Multi-Tier Async NVENC** + **NVDEC** LLM inference engine and embedded HTTP/SSE chat console running **Qwen4-35B-A3B EXL3-MCG** (`Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB`, 40 layers, 4.00 bpw routed MoE + 8.00 bpw dense spine and `lm_head` + 40.96 GB BF16 Layer-1 Engram PLE table) on an NVIDIA RTX 3090 Ti (GA102).

Zero `llama.cpp`, zero Python, zero external runtime dependencies beyond standard Linux CUDA (`libcuda.so.1`), NVENC (`libnvidia-encode.so.1`), and NVDEC (`libnvcuvid.so.1`).

## How It Computes on GA102 Video Coding Silicon

Every EXL3-MCG and BF16 linear projection across all 40 layers and the 248,320-vocab `lm_head`, plus every 4-stream Hyper-Connection and MoE/shared residual combine, executes genuinely across **multi-tier fixed-function video coding hardware** with **2-thread concurrent NVENC || NVDEC execution**:

1. **4K Multi-Tier NVENC H.264 ME-Only (`4096 x {400, 1024, 2048, 4096}` -> Exact 4x4-WHT SATD GEMV)**
   - Uses `NV_ENC_H264_MV_DATA::mbCost`, which on GA102 computes the bit-exact 4x4 Walsh-Hadamard `SATD(Ref - Inp)` directly into vidmem (`enableOutputInVidmem = 1`, zero PCIe copy). (`HEVC ME-Only` does not expose `mbCost` and rejects vidmem output on GA102.)
   - Moving from `1920x1080` (`1.71 GMAC/s`) to `4096x4096` (`65,536` MBs/frame, `2.34 GMAC/s` peak, `2.30-2.32 GMAC/s` sustained across 40 layers) eliminates the `~200 us` NVENC per-frame launch floor (`+35%` raw silicon rate, `11.9x` fewer frames/token).
   - Four dedicated fixed-width `4096 x H` tiers (`6,400`, `16,384`, `32,768`, `65,536` MBs) eliminate dead macroblock padding across every Qwen4 matrix shape (`GDN qkv` / `Attn q` / `PLE key` = `65,536 + 16,384`; `GDN out` / `Attn o` = `32,768 + 6,156`; `HC up` = `16,384`; `MoE down` = `6,144`), while small matrices spatially pack all `B` bit-planes into **1 single NVENC call**.
   - Dual-corner diagonal Gold-code pilot blocks (`b=0`, `b=15`, 32 `0/255` pixels) lock `mv = (0, 0)` on `100%` of macroblocks (`mv_lock_errors = 0` across > 1.4 billion 4K macroblocks), leaving 14 data 4x4 blocks (`224` MACs/MB). `B` dedicated vidmem MV buffers eliminate inner-loop stream syncs, and an activation-pack skip cache eliminates `36/38` redundant packs on `lm_head`.
2. **Flat-Pilot 4K HEVC Lossless Weight Transport + 2-Thread Zero-Bubble Lookahead Prefetcher**
   - GA102 NVDEC HEVC Lossless decode is bitstream-bandwidth bound at `~240-280 MB/s`. Leaving the deterministic `0/255` pilot corners flat `128` inside the HEVC video frame (stamped onto `d_ref` in `~2 us` post-NVDEC) cuts atlas size by `21%` and accelerates NVDEC by `+20.5%` at zero precision loss; matching 4 bpw MoE weight amplitude (`--moe-wrange 48`) shrinks MoE frames by `~48%` and drives MoE NVDEC to `~0.46 Gpx/s` (`4.01 GiB` warm atlas RAM vs `9.74 GiB` at 1080p).
   - A dedicated `pthread` NVDEC worker on a non-blocking CUDA stream decodes tile `k+1` (and cross-call lookahead Frame 0 of the next layer/projection!) into double-buffered `d_ref[cur_slot ^ 1]` **simultaneously while NVENC H.264 ME-Only executes tile `k` on `d_ref[cur_slot]`**, driving live `nvidia-smi dmon` to **`69.8%` avg ENC (`95%` pk) + `55.3%` avg DEC (`99%` pk) = `125.1%` combined video-silicon utilization**.
3. **Micro-Resolution `512x64` H.264 NVDEC Multi-Slice Explicit Weighted Biprediction**
   - Shrinks the 3-lane base-32 16-bit signed (`1024*hi + 32*mid + lo`, `log2_wd = 0`, `w0 = 2*k0, w1 = 2*k1`) H.264 `I_PCM + B_Bi_16x16` biprediction frame from `1920x1080` (`6.31 MB`, `19.18 ms/call`, `2.21 s/tok`) to **`512x64`** (`99.1 KB`, **`1.0-1.85 ms/call`**, **`0.12-0.15 s/tok`** = **`14.7x-18.4x` faster**) at identical **`95.86-96.47 dB` SQNR (`cos = 1.0000000`)**.
4. **Batched `T`-Token Expert-Grouped Video-Engine Prefill (`qwen4_prefill_batch_ex`)**
   - Decodes every dense matrix (`HC`, `PLE`, `GDN`, `Attn`, `router`, `shared_expert`) and every shared MoE expert **ONCE via NVDEC for all `T` prompt tokens**, spatially packs multiple prompt tokens into shared `4096x4096` ME-Only frames, and preserves exact causal conv1d, GDN recurrence, IMRoPE, KV cache, and PLE n-gram hashing (`3.44x-4.60x` faster pure video-engine prefill).

## Architecture

```text
╔═════════════════════════════════════════════════════════════════════════════════════════════════╗
║ HOST (Linux x86_64) | Standalone C/CUDA Binary: build/nvcodec-qwen4 (Zero llama.cpp / Python)   ║
║ MODEL: Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB (40L: 30x GDN, 10x Full-Attn, L1 PLE, 256-exp MoE)     ║
║ ┌──────────────────────────────────────────────┐   ┌──────────────────────────────────────────┐ ║
║ │ Host mmap Storage + Embedded HTTP/SSE Server │   │ 4K Flat-Pilot HEVC Lossless Weight Atlas │ ║
║ │ - Shards 00009..00014 (24.4 GB safetensors)  │   │ - 4 Tiers: 4096x{400, 1024, 2048, 4096}  │ ║
║ │ - embed_tokens BF16 [248320,2048] (970 MiB)  │   │ - Warm RAM footprint: 4.01 GiB (-59%)    │ ║
║ │ - ple_engram_bf16.gguf (40.96 GB, +192 B)    │   │ - Flat-128 pilots + native 4bpw MoE rng  │ ║
║ │ - Web UI (GET /) + /api/chat + /v1/chat      │   │ - Preserved across turns & mode toggles  │ ║
║ └───────────────────────┬──────────────────────┘   └────────────────────▲─────────────────────┘ ║
║                         │ token embd + PLE hash rows                    │ HEVC Annex-B I/O      ║
║                         ▼                                               ▼                       ║
║ ╔═════════════════════════════════════════════════════════════════════════════════════════════╗ ║
║ ║ NVIDIA GeForce RTX 3090 Ti (GA102 sm_86, 24,564 MiB VRAM, 17.47 GiB loaded in 4.5-4.9 s)    ║ ║
║ ║ Live dmon (153s): SM=9.5% | ENC=69.8% (pk 95%) | DEC=55.3% (pk 99%) | ENC+DEC=125.1%        ║ ║
║ ║                                                                                             ║ ║
║ ║ ┌──────────────────────────────────────────┐     ┌────────────────────────────────────────┐ ║ ║
║ ║ │ VRAM Weights (40/40 MoE GPU-resident)    │     │ 4K NVENC HEVC Lossless (4 Tiers)       │ ║ ║
║ ║ │ - Dense spine: 1,761.37 MiB (8bpw MCG)   │────▶│ - Cold flat-pilot encode (0.46 Gpx/s)  │ ║ ║
║ ║ │ - 40x MoE (256 exp): 15,510 MiB (4bpw)   │miss │ - 4,527 cold frames (16.9s / 9 toks)   │ ║ ║
║ ║ │ - lm_head [248320]: 485.48 MiB (8bpw)    │     └────────────────────┬───────────────────┘ ║ ║
║ ║ └─────────────────────┬────────────────────┘                          │ Annex-B (to atlas)  ║ ║
║ ║                       │ CUDA Glue (9.5% SM):                          ▼                     ║ ║
║ ║                       │ suh/H128, 4x4 WHT,       ┌────────────────────────────────────────┐ ║ ║
║ ║                       │ RMSNorm, GDN/GQA         │ Async NVDEC Worker Thread (4 HEVC Dec) │ ║ ║
║ ║                       ▼                          │ - Non-blocking dec_stream -> d_ref[s^1]│ ║ ║
║ ║ ┌──────────────────────────────────────────┐     │ - Cross-call lookahead prefetch!       │ ║ ║
║ ║ │ 4K NVENC H.264 ME-Only (4 Tiers)         │◀────┴────────────────────────────────────────┘ ║ ║
║ ║ │ - 4096x{400,1024,2048,4096} + B d_mv[B]  │ Double-buffered d_ref[0/1] + 2us pilot stamp   ║ ║
║ ║ │ - Fused MoE (6+6+4 / 4+4), GDN, Attn     │ (100% concurrent NVDEC || NVENC overlap!)      ║ ║
║ ║ │ - Batched T-token prefill (1x NVDEC)     │                                                ║ ║
║ ║ │ - 2.30-2.32 GMAC/s | mv_lock_errs = 0    │                                                ║ ║
║ ║ └─────────────────────┬────────────────────┘                                                ║ ║
║ ║                       │ GEMV/GEMM out -> 30x GDN / 10x Full-Attn / 40x MoE                  ║ ║
║ ║                       ▼                                                                     ║ ║
║ ║ ┌─────────────────────────────────────────────────────────────────────────────────────────┐ ║ ║
║ ║ │ Micro-Res 512x64 NVDEC H.264 Multi-Slice Explicit Weighted Biprediction (99.1 KB)       │ ║ ║
║ ║ │ - 3-lane base-32 16-bit signed linear combine (log2_wd=0, w0=2*k0, w1=2*k1 -> 96.25 dB) │ ║ ║
║ ║ │ - 120 combines/tok in 0.12-0.15 s/tok (14.7x-18.4x faster than 1080p bipred!)           │ ║ ║
║ ║ └──────────────────────────────────────────┬──────────────────────────────────────────────┘ ║ ║
║ ║                                            ▼                                                ║ ║
║ ║   Final HC Mixer -> lm_head [248320] (4K NVENC/NVDEC) -> Argmax / Top-K-P Sampler           ║ ║
║ ║   Decode: 14.54 s/tok warm (0.0688 tok/s, 4.04x) | Pure Prefill: 0.061-0.081 tok/s (4.6x)   ║ ║
║ ╚═════════════════════════════════════════════════════════════════════════════════════════════╝ ║
╚═════════════════════════════════════════════════════════════════════════════════════════════════╝
```

## Verified Hardware Results (RTX 3090 Ti, Driver 620.85, CUDA 13.5)

### Before vs After Optimization (1080p Serial Baseline vs 4K Multi-Tier Async Engine)
| Benchmark (`Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB`) | 1080p Serial Baseline (`wp=2/1, 8b/6b`) | **4K Multi-Tier Async (`wp=1/1, 6b/5b`)** | **Verified Speedup** |
|---|---|---|---|
| **Warm Decode** (`2 + 2 equals 4.<\|im_end\|>`, `9/9` exact) | `58.75 s/tok` median (`0.0170 tok/s`, `57.47-61.74 s`) | **`14.54 s/tok` median (`0.0688 tok/s`, `13.90-15.83 s`)** | **`4.04x` median (`4.23x` peak)** |
| **Cold Tok 1 Decode** (builds HEVC atlas from scratch) | `88.44 s` | **`27.57 s`** | **`3.21x` faster** |
| **100% Pure Video-Engine Prefill (`T=4` `"The capital of France is"`)** | `226.86 s` (`0.0176 tok/s`) | **`65.91 s` (`0.0607 tok/s`)** -> `" Paris. The"` (`3/3` exact) | **`3.44x` faster** |
| **100% Pure Video-Engine Batched Prefill (`T=25` chat prompt)** | `~1,418 s` (est. at `0.0176 tok/s`) | **`309.18 s` (`0.0809 tok/s`, `12.37 s/tok` cold)** | **`4.60x` faster** |
| **100% Pure Video-Engine Decode (`" Paris. The"`, `3/3` exact)** | `178.31 s` (`0.0168 tok/s`) | **`45.13 s` (`0.0665 tok/s`, warm `14.09 s`)** | **`3.95x` faster (`4.06x` warm)** |
| **H.264 NVDEC Weighted Biprediction (`120` combines/tok)** | `2.21 s/tok` (`1920x1080`, `96.25 dB`) | **`0.12-0.15 s/tok` (`512x64`, `96.25 dB`)** | **`14.7x-18.4x` faster** |
| **NVENC ME-Only Rate & Frame Launches** | `1.71 GMAC/s`, `34,368` frames/tok | **`2.30-2.32 GMAC/s`, `2,887` frames/tok (`mv_errs=0`)** | **`+35%` rate, `11.9x` fewer frames** |
| **HEVC Weight Atlas RAM (9-tok run)** | `9.74 GiB` | **`4.01 GiB`** | **`2.43x` smaller RAM** |
| **Live `nvidia-smi dmon` Silicon Saturation** | `SM=6.1%`, `ENC=50.2% (pk 66%)`, `DEC=39.1% (pk 55%)` | **`SM=9.5%`, `ENC=69.8% (pk 95%)`, `DEC=55.3% (pk 99%)` (`ENC+DEC=125.1%`)** | **True concurrent overlap (`94.8%` of samples)** |

### 40-Layer Parity & Causal Sabotage Verification (`248,320`-Vocab Logits vs FP32 CUDA)
| Run Mode | Prompt -> Output | Logit Parity vs `--mode ref-cuda` |
|---|---|---|
| `--mode nvcodec` (`--prefill-mode ref-cuda`, `wp=1/1, 6b/5b`) | `"What is 2 + 2? Answer in one short sentence."` -> **`2 + 2 equals 4.<\|im_end\|>`** (`9/9` exact) | **`cos = 0.9689196`**, `SQNR = 12.07 dB`, `KL = 9.53e-03`, `top1 = 1`, `mv_errs = 0` |
| **100% Pure** `--mode nvcodec --prefill-mode nvcodec` (`T=4`) | `--raw-prompt "The capital of France is"` -> **` Paris. The`** (`3/3` exact) | **`cos = 0.9778323`**, `SQNR = 13.58 dB`, `top1 = 1`, `top5 = 4/5`, `mv_errs = 0` |
| High-Precision Preset (`wp=1/1, 8b/6b, wrange=104`) | Same chat prompt -> **`2`** (`id=17`) | **`cos = 0.9864731`**, `SQNR = 15.66 dB`, `KL = 3.10e-03`, **`top5 = 5/5`** exact |
| Causal Sabotage `--sabotage-nvenc` | Same chat prompt -> `+xml` (`id=63616` vs `17`) | **`cos = -0.0002487`**, `SQNR = -64.67 dB`, `KL = 5.15e+04`, `top5 = 0/5` |
| Causal Sabotage `--sabotage-nvdec` | Same chat prompt -> `ary` (`id=640` vs `17`) | **`cos = 0.0002628`**, `SQNR = 0.00 dB`, `KL = 11.88`, `top5 = 0/5` |

### Unit Parity on Real EXL3-MCG Tensors (`build/test_nvcodec_compute`)
| Target | Metric vs CPU EXL3 / CUDA Oracle | Hardware Stats |
|---|---|---|
| `layers.39.mlp.experts.0.gate_proj` (`2048x512`, 4 bpw) 1-frame spatial | `cos = 0.9972483`, `SQNR = 22.60 dB` | `1` ME frame (`3.30 ms`), `1` HEVC dec (`3.00 ms`), `mv_errs = 0`, warm diff `4.77e-07` |
| `layers.39.self_attn.o_proj` (`4096x2048`, 8 bpw) 2-plane/8b async | `cos = 0.9999688`, `SQNR = 42.05 dB` | `18` ME frames (`65.64 ms`), `4` HEVC dec (`52.60 ms` overlapped), `mv_errs = 0` |
| Fused 4-op MoE pack (`experts.0..1 gate+up`) | `cos = 0.9969277`, `SQNR = 22.04 dB` | `6` ME frames (`19.50 ms`), `mv_errs = 0` |
| Batched `T=4` video-engine prefill (`experts.0.gate_proj`) | `cos = 0.9968973`, `SQNR = 22.04 dB` | `1` HEVC dec (`2.87 ms` for all 4 toks), `6` ME frames (`18.99 ms`), `mv_errs = 0` |
| `512x64` H.264 NVDEC Multi-Slice Bipred (`12` seqs, `4x2048`) | `cos = 1.0000000`, `SQNR = 95.86-96.47 dB` | `avg = 1.851 ms/call` (`10.4x` faster than 1080p) |

## Building

Requires Linux x86_64, `gcc`, CUDA toolkit (`nvcc`), and an NVIDIA driver with NVENC API 13.1+ and CUVID (`libnvidia-encode.so.1`, `libnvcuvid.so.1`). MIT-licensed `nv-codec-headers` are vendored under `third_party/nv-codec-headers`.

```bash
# Default build targets Ampere (sm_86); override ARCH for other GPUs (e.g. ARCH=sm_89)
make -j8

# Optional GA102 silicon probes (resolution/codec/entropy/tier sweeps) and real-tensor unit tests
make probes tests
```

## Model Files

1. Download shards `00009` through `00014` plus tokenizer/config files from `Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB` into a local directory (shards `00001..00008` hold only the BF16 PLE n-gram table shards).
2. Place the bit-exact 40.96 GB BF16 PLE Engram GGUF table (`Qwen4-35B-A3B-BF16-00003-of-00003.gguf`, 40,960,917,696 bytes, raw BF16 rows starting at byte offset 192) as `<model_dir>/ple_engram_bf16.gguf` (or pass `--ple /path/to/ple_engram_bf16.gguf`).

## Usage

### Live Web Chat UI + OpenAI-Compatible API
```bash
./build/nvcodec-qwen4 \
  --model /path/to/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB \
  --serve 8188 --host 127.0.0.1 --hevc-cache-gb 12
```
Open `http://127.0.0.1:8188/` for the streaming chat console with live `nvidia-smi dmon` NVENC/NVDEC/SM bars, 41-step per-layer progress, in-place compute/precision switching (preserving the warm 4K HEVC atlas), and live causal sabotage switches.

Endpoints:
- `GET /`: embedded chat UI
- `GET /api/status`: model load state, VRAM allocation, context position
- `GET /api/telemetry`: live GPU `sm`/`enc`/`dec`/W/C/VRAM + NVENC/NVDEC frame counters
- `POST /api/chat`: Server-Sent Events (`status`, `progress`, `token`, `done`)
- `POST /api/stop` / `POST /api/reset`: layer-boundary cancellation and context reset
- `POST /v1/chat/completions`: OpenAI-compatible JSON or SSE streaming

### CLI Inference
```bash
# 100% pure 4K batched NVENC + NVDEC prefill and decode (default fastest Pareto preset)
./build/nvcodec-qwen4 \
  --model /path/to/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB \
  --mode nvcodec --prefill-mode nvcodec \
  --raw-prompt --prompt "The capital of France is" --max-tokens 8

# Fast CUDA prefill + 4K Async NVENC/NVDEC decode (~14.5 s/tok warm, 0.069 tok/s)
./build/nvcodec-qwen4 \
  --model /path/to/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB \
  --mode nvcodec --prefill-mode ref-cuda \
  --prompt "What is 2 + 2? Answer in one short sentence." --max-tokens 16

# High-precision preset (cos=0.9865, 5/5 exact top-5)
./build/nvcodec-qwen4 \
  --model /path/to/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB \
  --mode nvcodec --prefill-mode ref-cuda \
  --wplanes-dense 1 --wplanes-moe 1 --act-bits-dense 8 --act-bits-moe 6 --moe-wrange 104
```

## Repository Layout

- `src/nvcodec_compute.{h,cu}`: 4-tier `4096x{400,1024,2048,4096}` H.264 ME-Only SATD GEMV, flat-pilot HEVC Lossless NVENC->NVDEC weight transport + RAM atlas cache, 2-thread cross-call lookahead prefetcher, batched `T`-token GEMM, `512x64` H.264 NVDEC 3-lane weighted biprediction, CUDA parity oracle, causal sabotage hooks.
- `src/qwen4_engine.{h,cu}`: standalone 40-layer Qwen4-35B-A3B EXL3-MCG engine (4-stream HC, Layer-1 dilated PLE, 30x GDN, 10x Full-Attn IMRoPE, 40x top-8/256 fused MoE + shared expert, expert-grouped batched video-engine prefill, per-layer cancellation & progress callbacks).
- `src/safetensors.{h,c}`, `src/tokenizer.{h,c}`: zero-dependency multi-shard `mmap` safetensors loader and Qwen4 byte-level BPE tokenizer.
- `src/server.{h,c}`, `src/web_ui.html`, `src/gen_web_ui_h.c`: pure-C POSIX HTTP/1.1 + SSE server, live `dmon` telemetry thread, and embedded mission-control web UI.
- `src/probe_*.c`, `src/test_*.{c,cu}`: standalone GA102 NVENC/NVDEC resolution, codec, entropy, concurrency, and tier probes plus real-tensor parity/sabotage unit tests.
- `third_party/nv-codec-headers/`: MIT-licensed FFmpeg NVIDIA Video Codec SDK 13.1 headers.
