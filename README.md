# nvcodec-qwen4

Standalone, zero-dependency C/CUDA + **1080p NVENC** + **1080p NVDEC** LLM inference engine and embedded HTTP/SSE chat console running **Qwen4-35B-A3B EXL3-MCG** (`Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB`, 40 layers, 4.00 bpw routed MoE + 8.00 bpw dense spine and `lm_head` + 40.96 GB BF16 Layer-1 Engram PLE table) on an NVIDIA RTX 3090 Ti (GA102).

Zero `llama.cpp`, zero Python, zero external runtime dependencies beyond standard Linux CUDA (`libcuda.so.1`), NVENC (`libnvidia-encode.so.1`), and NVDEC (`libnvcuvid.so.1`).

## How It Computes on 1080p Video Coding Silicon

Every EXL3-MCG and BF16 linear projection across all 40 layers and the 248,320-vocab `lm_head`, plus every 4-stream Hyper-Connection and MoE/shared residual combine, executes across **four concurrent 1080p hardware video codec sessions**:

1. **1080p NVENC Session 1 (`H.264 ME-Only` -> Exact 4x4 Walsh-Hadamard SATD GEMV)**
   - Uses `NV_ENC_H264_MV_DATA::mbCost`, which on GA102 computes the bit-exact 4x4 Walsh-Hadamard `SATD(Ref - Inp)` directly into vidmem (`enableOutputInVidmem = 1`, zero PCIe copy).
   - Each `1920x1080` NV12 frame packs `8,040` active `16x16` macroblocks. Every MB is locked to `mv = (0, 0)` with **dual-corner diagonal Gold-code pilot blocks** (`b=0` at `(0,0)` and `b=15` at `(12,12)`, 32 `0/255` pixels) leaving **14 data 4x4 blocks** (`224` MACs/MB, `1,800,960` MACs per 1080p frame).
   - Weight tiles enforce `|H4 W H4^T| <= 112` while bipolar activation bit-planes encode `B = 128 + 7 * H4(s)H4^T`, keeping every Hadamard residual non-negative so `SATD = 12,544 - 0.5 * <W_hat, s>` recovers the exact integer Hadamard-domain inner product (`mv_lock_errors = 0` across > 3.3 billion macroblocks).
   - Dense 8 bpw spine and `lm_head` layers use a **2-plane residual split** (`W_hi + W_lo`, 8-bit activations -> `42.05 dB` SQNR, `cos = 0.9999688` per matrix); 4 bpw MoE experts use 1 weight plane with 6-bit activations (`27.62 dB` SQNR, `cos = 0.9991341`).
2. **1080p NVENC Session 2 (`HEVC Lossless P1`) + 1080p NVDEC Session 1 (`HEVC Decoder`)**
   - Unpacked 1080p weight frames are lossless-encoded into a configurable host-RAM Annex-B video atlas (`--hevc-cache-gb 16`, storing both the 1080p HEVC bitstream and per-MB scale/bias metadata) and decoded directly into `d_ref` via 1080p NVDEC.
   - On cache hits (`81.6%` to `87.7%` warm), the CUDA weight-unpack kernel is skipped completely: weights flow strictly from host HEVC bitstreams -> 1080p NVDEC -> `d_ref` -> 1080p NVENC ME-Only with `0.000000e+00` bit difference.
3. **1080p NVDEC Session 2 (`H.264 Main Profile Multi-Slice Explicit Weighted Biprediction`)**
   - Synthesizes compliant 1080p H.264 Annex-B streams (`disable_deblocking_filter_idc = 1`, `I_PCM` references `R0`/`R1` + multi-slice `B_Bi_16x16`) executing `out[s] = wa[s]*a[s] + wb[s]*b[s]` inside NVDEC's weighted-prediction hardware.
   - Uses a **3-lane base-32 16-bit signed representation** (`1024*hi + 32*mid + lo`, `log2_wd = 0`, exact even per-slice weights `w0 = 2*k0, w1 = 2*k1`, zero HI/MID truncation error) achieving `95.86-96.47 dB` SQNR (`cos = 1.0000000`) across all 80 four-stream Hyper-Connection combines and 40 MoE/shared combines (`120` 1080p frames/token).
4. **Standalone Qwen4-35B-A3B Engine + Pure-C HTTP/SSE Web Chat Console**
   - Implements the complete 40-layer Qwen4-35B-A3B architecture from scratch: 4-stream Hyper-Connections, Layer-1 dilated causal Engram PLE (16 n-gram hash heads reading the 40.96 GB BF16 table via `mmap`), 30 Gated DeltaNet layers (`sigmoid` output gate), 10 Full-Attention layers with IMRoPE and GQA, 40 top-8/256 MoE + shared expert layers, byte-level BPE tokenizer, and an embedded multi-threaded POSIX HTTP/1.1 + SSE web console (`--serve 8188`) with live `nvidia-smi dmon` telemetry and OpenAI-compatible `/v1/chat/completions`.

## Architecture

```text
╔═════════════════════════════════════════════════════════════════════════════════════════════════╗
║ HOST (Linux x86_64) | Standalone C/CUDA Binary: build/nvcodec-qwen4 (Zero llama.cpp / Python)   ║
║ MODEL: Mia-AiLab/Qwen4-35B-A3B-EXL3-24GB (40L: 30x GDN, 10x Full-Attn, L1 PLE, 256-exp MoE)     ║
║ ┌──────────────────────────────────────────────┐   ┌──────────────────────────────────────────┐ ║
║ │ Host mmap Storage + Embedded HTTP/SSE Server │   │ 1080p HEVC Lossless Weight Video Atlas   │ ║
║ │ - Shards 00009..00014 (24.4 GB safetensors)  │   │ - Configurable RAM cache (default 12-16G)│ ║
║ │ - embed_tokens BF16 [248320,2048] (970 MiB)  │   │ - Warm cache hit rate: 81.6% - 87.7%     │ ║
║ │ - ple_engram_bf16.gguf (40.96 GB, +192 B)    │   │ - Stores Annex-B + mb_wscale/mb_what_sum │ ║
║ │ - Web UI (GET /) + /api/chat + /v1/chat      │   │ - Preserved across turns & mode toggles  │ ║
║ └───────────────────────┬──────────────────────┘   └────────────────────▲─────────────────────┘ ║
║                         │ token embd + PLE hash rows                    │ HEVC Annex-B I/O      ║
║                         ▼                                               ▼                       ║
║ ╔═════════════════════════════════════════════════════════════════════════════════════════════╗ ║
║ ║ NVIDIA GeForce RTX 3090 Ti (GA102 sm_86, 24,564 MiB VRAM, 17.47 GiB loaded in 4.1-5.7 s)    ║ ║
║ ║ Live dmon (403-558s active): SM=6.0-6.1% | ENC=50.2-52.4% (pk 68%) | DEC=38.0-39.1% (pk 55%)║ ║
║ ║                                                                                             ║ ║
║ ║ ┌──────────────────────────────────────────┐     ┌────────────────────────────────────────┐ ║ ║
║ ║ │ VRAM Weights (40/40 MoE GPU-resident)    │     │ 1080p NVENC Session 2 (HEVC Lossless)  │ ║ ║
║ ║ │ - Dense spine: 1,761.37 MiB (8bpw MCG)   │────▶│ - Encodes 1920x1080 NV12 weight tiles  │ ║ ║
║ ║ │ - 40x MoE (256 exp): 15,510 MiB (4bpw)   │miss │ - 7,527 cold frames (9-tok run)        │ ║ ║
║ ║ │ - lm_head [248320]: 485.48 MiB (8bpw)    │     └────────────────────┬───────────────────┘ ║ ║
║ ║ └─────────────────────┬────────────────────┘                          │ Annex-B (to atlas)  ║ ║
║ ║                       │ CUDA Glue (6.0% SM):                          ▼                     ║ ║
║ ║                       │ suh/H128, 4x4 WHT,       ┌────────────────────────────────────────┐ ║ ║
║ ║                       │ RMSNorm, GDN/GQA         │ 1080p NVDEC Session 1 (HEVC Decoder)   │ ║ ║
║ ║                       ▼                          │ - Decodes cached/fresh 1080p weights   │ ║ ║
║ ║ ┌──────────────────────────────────────────┐     │ - 40,824 frames (0 err, 81.6-87.7% hit)│ ║ ║
║ ║ │ 1080p NVENC Session 1 (H.264 ME-Only)    │◀────┴────────────────────────────────────────┘ ║ ║
║ ║ │ - Dual-corner pilot lock (b=0, b=15)     │ d_ref NV12 (0 unpack on HEVC cache hit)        ║ ║
║ ║ │ - 14 data 4x4 blks = 224 MACs/MB         │                                                ║ ║
║ ║ │ - 2-plane 8b dense / 1-plane 6b MoE      │                                                ║ ║
║ ║ │ - 1,140-1,174 FPS | mv_lock_errs = 0     │                                                ║ ║
║ ║ │ - Vidmem MV SATD -> exact WHT dot prod   │                                                ║ ║
║ ║ └─────────────────────┬────────────────────┘                                                ║ ║
║ ║                       │ GEMV out -> 30x GDN / 10x Full-Attn / 40x MoE                       ║ ║
║ ║                       ▼                                                                     ║ ║
║ ║ ┌─────────────────────────────────────────────────────────────────────────────────────────┐ ║ ║
║ ║ │ 1080p NVDEC Session 2 (H.264 Multi-Slice Explicit Weighted Biprediction)                │ ║ ║
║ ║ │ - 3-lane base-32 16-bit signed linear combine (log2_wd=0, w0=2*k0, w1=2*k1 -> 96 dB)    │ ║ ║
║ ║ │ - Executes 80x 4-stream HC combines + 40x MoE/shared combines = 120 1080p frames/tok    │ ║ ║
║ ║ └──────────────────────────────────────────┬──────────────────────────────────────────────┘ ║ ║
║ ║                                            ▼                                                ║ ║
║ ║   Final HC Mixer -> lm_head [248320] (NVENC/NVDEC) -> Argmax / Top-K-P Sampler              ║ ║
║ ║   Parity: cos=0.9865-0.9960 | top5=5/5 | 9/9 & 3/3 exact tok match | Sabotage: cos~0.0002   ║ ║
║ ╚═════════════════════════════════════════════════════════════════════════════════════════════╝ ║
╚═════════════════════════════════════════════════════════════════════════════════════════════════╝
```

## Verified Hardware Results (RTX 3090 Ti, Driver 620.85, CUDA 13.5)

### Unit Parity on Real EXL3-MCG Tensors (`build/test_nvcodec_compute`)
| Target | Metric vs CPU EXL3 Oracle | Hardware Stats |
|---|---|---|
| `layers.39.mlp.experts.0.gate_proj` (`2048x512`, 4 bpw) CUDA ref | `cos = 1.0000000`, `SQNR = 121.61 dB` | `max_abs = 3.10e-06` |
| `layers.39.mlp.experts.0.gate_proj` 1-plane/6b NVENC+NVDEC | `cos = 0.9991341`, `SQNR = 27.62 dB` | `6` ME frames (`7.06 ms`), `mv_errs = 0`, warm HEVC diff `0.00e+00` |
| `layers.39.self_attn.o_proj` (`4096x2048`, 8 bpw) CUDA ref | `cos = 1.0000000`, `SQNR = 118.27 dB` | `max_abs = 9.69e-06` |
| `layers.39.self_attn.o_proj` 2-plane/8b NVENC+NVDEC | `cos = 0.9999688`, `SQNR = 42.05 dB` | `80` ME frames (`71.12 ms`), `mv_errs = 0`, warm HEVC diff `0.00e+00` |
| 1080p H.264 NVDEC Multi-Slice Bipred (`12` seqs, `4x2048`) | `cos = 1.0000000`, `SQNR = 95.86-96.47 dB` | `avg = 19.18 ms/call`, `0` parser stalls |

### Full 40-Layer Inference, Logit Parity, Causal Sabotage & Live `nvidia-smi dmon`
| Run Mode | Prompt -> Output | 248,320-Logit Parity vs FP32 CUDA | Telemetry & Throughput |
|---|---|---|---|
| `--mode ref-cuda` (Oracle) | `"What is 2 + 2? Answer in one short sentence."` -> `2 + 2 equals 4.<\|im_end\|>` | Control (`cos = 1.0000000`) | `19.60 tok/s` prefill, `21.22 tok/s` decode (`0.424 s`) |
| `--mode nvcodec` (`--prefill-mode ref-cuda`) | Same prompt -> **`2 + 2 equals 4.<\|im_end\|>`** (`9/9` exact token match) | **`cos = 0.9865181`**, `KL = 2.55e-03`, `top1 = 1`, **`top5 = 5/5`** | `309,312` ME frames (`385.45B` MACs, `1,140.3 FPS`, `mv_errs = 0`), `40,824` HEVC dec (`81.6%` hit), `1,080` bipred; cold tok1 `88.44 s`, warm tok2..9 `57.47-61.74 s` (median `58.75 s`). **`dmon` (558s): `SM = 6.1%`, `ENC = 50.2%` (pk `66%`), `DEC = 39.1%` (pk `55%`)** |
| **100% Pure** `--mode nvcodec --prefill-mode nvcodec` | `--raw-prompt "The capital of France is"` -> **` Paris. The`** (`3/3` exact match) | **`cos = 0.9959593`**, `SQNR = 20.93 dB`, `KL = 1.30e-02`, **`top5 = 5/5`** exact rank order | Zero CUDA GEMVs in prefill or decode (`4` prefill + `3` decode toks); `1,174.2 FPS` ME, `mv_errs = 0`, `87.7%` HEVC hit. **`dmon` (403s active): `SM = 6.0%`, `ENC = 52.4%` (pk `68%`), `DEC = 38.0%` (pk `55%`)** |
| Causal Sabotage `--sabotage-nvenc` | Same chat prompt -> `+xml` (`id=63616` vs `17`) | **`cos = -0.0002448`**, `SQNR = -65.85 dB`, `KL = 5.89e+04`, `top5 = 0/5` | Zeroing NVENC vidmem MV output destroys logits |
| Causal Sabotage `--sabotage-nvdec` | Same chat prompt -> `ary` (`id=640` vs `17`) | **`cos = 0.0002507`**, `SQNR = 0.00 dB`, `KL = 11.88`, `top5 = 0/5` | Zeroing NVDEC decoded frame destroys logits |

## Building

Requires Linux x86_64, `gcc`, CUDA toolkit (`nvcc`), and an NVIDIA driver with NVENC API 13.1+ and CUVID (`libnvidia-encode.so.1`, `libnvcuvid.so.1`). MIT-licensed `nv-codec-headers` are vendored under `third_party/nv-codec-headers`.

```bash
# Default build targets Ampere (sm_86); override ARCH for other GPUs (e.g. ARCH=sm_89)
make -j8

# Optional hardware silicon probes and real-tensor unit tests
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
  --serve 8188 --host 127.0.0.1 --hevc-cache-gb 16
```
Open `http://127.0.0.1:8188/` for the streaming chat console with live `nvidia-smi dmon` NVENC/NVDEC/SM bars, 41-step per-layer progress, in-place compute/precision switching (preserving the warm HEVC atlas), and live causal sabotage switches.

Endpoints:
- `GET /`: embedded chat UI
- `GET /api/status`: model load state, VRAM allocation, context position
- `GET /api/telemetry`: live GPU `sm`/`enc`/`dec`/W/C/VRAM + NVENC/NVDEC frame counters
- `POST /api/chat`: Server-Sent Events (`status`, `progress`, `token`, `done`)
- `POST /api/stop` / `POST /api/reset`: layer-boundary cancellation and context reset
- `POST /v1/chat/completions`: OpenAI-compatible JSON or SSE streaming

### CLI Inference
```bash
# 100% pure 1080p NVENC + 1080p NVDEC prefill and decode
./build/nvcodec-qwen4 \
  --model /path/to/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB \
  --mode nvcodec --prefill-mode nvcodec \
  --hevc-transport 1 --nvdec-bipred 1 \
  --wplanes-dense 2 --wplanes-moe 1 \
  --act-bits-dense 8 --act-bits-moe 6 \
  --hevc-cache-gb 16 --raw-prompt \
  --prompt "The capital of France is" --max-tokens 8

# Fast CUDA prefill + 1080p NVENC/NVDEC decode (with optional causal sabotage proof)
./build/nvcodec-qwen4 \
  --model /path/to/Mia-AiLab-Qwen4-35B-A3B-EXL3-24GB \
  --mode nvcodec --prefill-mode ref-cuda \
  --prompt "What is 2 + 2? Answer in one short sentence." --max-tokens 12
```

## Repository Layout

- `src/nvcodec_compute.{h,cu}`: 1080p NVENC ME-Only SATD GEMV, 1080p HEVC Lossless NVENC->NVDEC weight transport + RAM atlas cache, 1080p H.264 NVDEC multi-slice 3-lane weighted biprediction, CUDA parity oracle, causal sabotage hooks.
- `src/qwen4_engine.{h,cu}`: standalone 40-layer Qwen4-35B-A3B EXL3-MCG engine (4-stream HC, Layer-1 dilated PLE, 30x GDN, 10x Full-Attn IMRoPE, 40x top-8/256 MoE + shared expert, per-layer cancellation & progress callbacks).
- `src/safetensors.{h,c}`, `src/tokenizer.{h,c}`: zero-dependency multi-shard `mmap` safetensors loader and Qwen4 byte-level BPE tokenizer.
- `src/server.{h,c}`, `src/web_ui.html`, `src/gen_web_ui_h.c`: pure-C POSIX HTTP/1.1 + SSE server, live `dmon` telemetry thread, and embedded mission-control web UI.
- `src/probe_*.c`, `src/test_*.{c,cu}`: standalone GA102 NVENC/NVDEC silicon probes and real-tensor parity/sabotage harnesses.
- `third_party/nv-codec-headers/`: MIT-licensed FFmpeg NVIDIA Video Codec SDK 13.1 headers.
