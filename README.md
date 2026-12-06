# qwen-vx

Inference for **Qwen** models written in [Vx](https://github.com/vx-lang/Vx), using `std::nn` GPU kernels and an in-Vx tokenizer.

This is a fork of [`vx-lang/qwen-vx`](https://github.com/vx-lang/qwen-vx) adding portable **NVIDIA CUDA** support and the newer **Qwen4 / Qwen3.8-Flash-Next** (`qwen4_moe` / `qwen4_exp`) architectures, while preserving upstream Apple Silicon models and tooling.

## Supported Models

| Model | Architecture | Formats | GPU VRAM | Host RAM (mmap) | Hardware |
| --- | --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** | `qwen4_moe` (40L, Hyper-Connections `hc_count=4`, DeltaNet + QSA, PLE) | Native FP8-MoE, BF16 | ~38 GB (FP8-MoE) | ~20.5 GB (PLE) | NVIDIA CUDA (tested on H100 80 GB, RTX 5070) |
| **Qwen3.8-Flash-Next** | `qwen4_exp` (48L, 512 experts top-10, 3:1 DeltaNet + QSA, PLE) | `Q4_0` + 6-bit `lm_head`, FP8-MoE, BF16 | ~67.0 GiB (`Q4_0` + Q6) | ~47.7 GiB / 51.2 GB (FP8 PLE) | Single NVIDIA H100 80 GB (in `Q4_0` + Q6) |
| **Qwen3.6-35B-A3B** | Hybrid Gated DeltaNet + full attention MoE, MTP | `Q4_0` + 6-bit `lm_head` | ~21 GB unified | — | Apple Silicon (upstream), NVIDIA CUDA |
| **Qwen3-Coder-30B-A3B** | Sparse MoE | `Q4_0` | — | — | Apple Silicon (upstream), NVIDIA CUDA |
| **Qwen2.5-Coder** (0.5B / 7B) | Dense | BF16, FP8, `Q4_0` | — | — | Apple Silicon (upstream), NVIDIA CUDA |

---

## Quick Start: NVIDIA GPUs (CUDA / H100)

The NVIDIA CUDA path requires the [`feat/qwen4-h100-support`](https://github.com/KrispWaffle/Vx/tree/feat/qwen4-h100-support) branch of `KrispWaffle/Vx` (adds NVPTX `gpu.subgroup_reduce` lowering, `std::nn` FP8 MoE kernels, and `nn_top_k` up to 2,048 experts).

### 1. Build Vx with CUDA and set up Python

```sh
# Build Vx with CUDA enabled
git clone -b feat/qwen4-h100-support https://github.com/KrispWaffle/Vx.git ~/Vx
cd ~/Vx && source config.local && cargo build --release -j $(($(nproc) - 2))

# Clone this repo and install Python 3.12+ conversion dependencies
git clone https://github.com/KrispWaffle/qwen4-vx.git ~/qwen4-vx
cd ~/qwen4-vx
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

### 2. Compile the GPU binary once

Compile a standalone `-O2` binary once — the same executable runs any supported `.vxw` weight file. Replace `h100-sxm.vx` with another fleet file in `~/Vx/fleet/` (such as `rtx-5070.vx`) for a different NVIDIA GPU.

```sh
source ~/Vx/config.local

# Two helper files are not Vx code: CUDA kernels for prefill and AVX-512 code for MoE layers on the CPU.
# The CPU needs AVX-512. Use sm_90 for an H100 and sm_120 for an RTX 50-series GPU.
# clang needs the empty header: CUDA 12 and later do not ship it.
mkdir -p build/inc && touch build/inc/curand_mtgp32_kernel.h
clang++ -x cuda --cuda-gpu-arch=sm_90 --cuda-path=/usr/local/cuda -Ibuild/inc -O3 \
    -c src/tc_prefill.cu -o build/tc_prefill.o
clang -O3 -march=native -ffast-math -fno-finite-math-only -c src/cpu_bf16.c -o build/cpu_bf16.o

~/Vx/target/release/vxc -O2 -c src/main.vx --package qwen=src --host default \
    --machine ~/Vx/fleet/h100-sxm.vx -o build/qwen-h100.o
DISP_DIR=$(dirname "$(find ~/Vx/target/release -name 'libvx_cuda_dispatch.so' | head -n 1)")
clang build/qwen-h100.o build/tc_prefill.o build/cpu_bf16.o \
    -L"$HOME/Vx/target/release" -L"$DISP_DIR" -L/usr/local/cuda/lib64 \
    -lvx_std_core -lvx_cuda_dispatch -lcudart \
    -Wl,-rpath,"$HOME/Vx/target/release" -Wl,-rpath,"$DISP_DIR" -Wl,-rpath,/usr/local/cuda/lib64 \
    -lstdc++ -lm -lpthread -ldl -o qwen-h100
```

### 3. Download, convert, and run a model

#### Qwen4-35B-A3B-FP8 (~60 GB download, ~38 GB VRAM + 20.48 GB host-mmap PLE)

Streams native `[128, 128]` block-FP8 routed experts and FP8 PLE shards directly into a 55 GiB `.vxw` file with zero re-quantization, and converts `tiktoken.model`:

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
python3 scripts/convert.py ~/models/Qwen4-35B-A3B-FP8 ~/models/qwen4-35b-fp8.vxw
python3 scripts/convert_tokenizer.py --any-unicode ~/models/Qwen4-35B-A3B-FP8 ~/models/qwen4.vxt

# Run on H100 (add --think to enable reasoning)
VX_ENABLE_CPU_FALLBACK=0 ./qwen-h100 ~/models/qwen4-35b-fp8.vxw \
    --tokenizer ~/models/qwen4.vxt \
    --chat --prompt "Write a concise C++ function that reverses a UTF-8 string." --steps 512
```

#### Qwen3.8-Flash-Next (~185.5 GB download, 67.0 GiB VRAM + 51.2 GB host-mmap PLE)

Converting directly from `Qwen/Qwen3.8-Flash-Next-FP8` with `--q4 --q6-lm-head` quantizes the GPU matrices to `Q4_0` + 6-bit `lm_head` (**67.0 GiB VRAM**, leaving ~12.7 GiB free on a single 80 GB H100 for KV cache and scratch) while streaming the 51.2 GB (47.7 GiB) FP8 PLE table verbatim in host RAM:

```sh
hf download Qwen/Qwen3.8-Flash-Next-FP8 --local-dir ~/models/Qwen3.8-Flash-Next-FP8
python3 scripts/convert.py --q4 --q6-lm-head \
    ~/models/Qwen3.8-Flash-Next-FP8 ~/models/qwen38-flash-q4q6.vxw
python3 scripts/convert_tokenizer.py --any-unicode \
    ~/models/Qwen3.8-Flash-Next-FP8 ~/models/qwen38-flash.vxt

# Run on a single 80 GB H100 (add --think for xhigh reasoning)
VX_ENABLE_CPU_FALLBACK=0 ./qwen-h100 ~/models/qwen38-flash-q4q6.vxw \
    --tokenizer ~/models/qwen38-flash.vxt \
    --chat --prompt "Write a concise Rust program that solves N-Queens." --steps 1024
```

#### Qwen4-35B-A3B on a 12 GB GPU (RTX 5070, 262K context)

A 12 GB GPU cannot hold all 40 MoE layers. `--cpu-moe N` keeps `N` of the MoE layers in host RAM. The CPU and the GPU then share the work of those layers. This setup was tested on an RTX 5070 with a Ryzen 7 7800X3D and 32 GB of RAM.

Build the binary as in step 2 with `--cuda-gpu-arch=sm_120`, `rtx-5070.vx` and the name `qwen-rtx5070`. Then convert the weights to `Q4_0` with a 4-bit PLE table, and convert the MTP head:

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8
python3 scripts/convert.py --q4 --q6-lm-head \
    ~/models/Qwen4-35B-A3B-FP8 ~/models/qwen4-35b-q4q6.vxw
clang -O3 -march=native scripts/convert_ple4.c -lm -lpthread -o scripts/convert_ple4
scripts/convert_ple4 ~/models/qwen4-35b-q4q6.vxw ~/models/qwen4-35b-q4q6-ple4.vxw
python3 scripts/convert_qwen4_mtp.py ~/models/Qwen4-35B-A3B-FP8 ~/models/qwen4-35b-mtp-q4.vxw
python3 scripts/convert_tokenizer.py --any-unicode ~/models/Qwen4-35B-A3B-FP8 ~/models/qwen4-35b.vxt

./qwen-rtx5070 ~/models/qwen4-35b-q4q6-ple4.vxw --tokenizer ~/models/qwen4-35b.vxt \
    --context 262144 --kv-q4 --cpu-moe 22 \
    --mtp-weights ~/models/qwen4-35b-mtp-q4.vxw --mtp 1 \
    --chat --prompt "Write a concise C++ function that reverses a UTF-8 string." --steps 512
```

`web/server.py` serves a local chat page that uses the same binary: `python3 web/server.py --kv-q4`, then open `http://127.0.0.1:8772`.

---

## CLI Options

| Option | What it does |
| --- | --- |
| `--prompt TEXT`, `--prompt-file FILE` | Prompt text (requires `--tokenizer FILE`). |
| `--chat` | Formats the prompt using the model's chat template and prints only the reply. |
| `--think` | With `--chat`, enables reasoning (`<think>` on Qwen3.5/3.6, `high` on Qwen4, `xhigh` on Qwen3.8-Flash-Next). |
| `--steps N` | Generates at most `N` tokens (also stops at the end-of-reply special token). |
| `--ignore-eos` | Keeps generating for all `--steps` tokens instead of stopping at end-of-reply. |
| `--tokens IDS`, `--lines` | Prompt as comma-separated token IDs, and output in `scripts/reference.py` format. |
| `--session` | Keeps the model and KV cache alive across turns for `scripts/chat.py`. |
| `--context N` | *(Qwen4)* The most tokens that the KV cache holds. |
| `--kv-q4` | *(Qwen4)* Stores the KV cache as 4-bit codes, which fits a 262K context in 12 GB. |
| `--cpu-moe N`, `--threads T` | *(Qwen4)* Keeps `N` of the MoE layers in host RAM and uses `T` CPU threads for them. |
| `--mtp-weights FILE` | *(Qwen4)* The MTP head from `scripts/convert_qwen4_mtp.py`. With it, `--mtp K` drafts up to `K` tokens. |
| `--mtp K[,L]` | *(Qwen3.6)* Drafts tokens with the MTP layer: up to `K` while most drafts match, up to `L` when nearly all match. |
| `--draft D[,M]` | *(Qwen3.6)* Drafts up to `D` tokens from context matches (with `--mtp`, requires a match of at least `M` tokens, default `16`). |

Drafting (`--mtp` / `--draft`) verifies every draft token and produces identical text to greedy decoding without drafts. See the top comment in [`src/main.vx`](src/main.vx) for all flags.

---

## Tests

Tests run on tiny synthetic models with random weights against the NumPy reference (`scripts/reference.py`), so no model download is needed:

```sh
pip install -r requirements-test.txt

# NVIDIA GPU: run Qwen4 and 512-expert Qwen3.8-Flash-Next checks (BF16, FP8-MoE, Q4_0+Q6)
VX_FLEET=~/Vx/fleet VX_MACHINE=rtx-5070.vx VX_ENABLE_CPU_FALLBACK=0 \
    tests/run.sh tests/generate_qwen4.vx tests/generate_qwen38_flash.vx

# Apple Silicon (defaults to m4-uma.vx) or full suite
tests/run.sh
```

---

## Apple Silicon (Upstream `vx-lang/qwen-vx`)

Upstream [`vx-lang/qwen-vx`](https://github.com/vx-lang/qwen-vx) targets Apple Silicon Macs using the prebuilt Vx release in [`VX_VERSION`](VX_VERSION) (`v0.0.6`).

### Install Vx and run Qwen3.6-35B-A3B on macOS

```sh
brew install llvm@22 z3
curl -fsSL https://vxlang.org/install.sh | VX_VERSION=$(cat VX_VERSION) sh
export PATH="$HOME/.vx/bin:$PATH"

python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
hf download Qwen/Qwen3.6-35B-A3B --local-dir ~/models/Qwen3.6-35B-A3B
python3 scripts/convert.py --q4 --q6-lm-head ~/models/Qwen3.6-35B-A3B qwen36.vxw
python3 scripts/convert_tokenizer.py ~/models/Qwen3.6-35B-A3B qwen36.vxt

vxc -O2 src/main.vx --package qwen=src --host default \
    --machine ~/.vx/current/fleet/m4-uma.vx -- qwen36.vxw --tokenizer qwen36.vxt \
    --chat --prompt "Write a C++ function that reverses a string." --steps 512 --mtp 3,5 --draft 11
```

Expect `W1029` warnings from `vxc` on functions with dynamic shapes; always pass `-O2` when timing runs. See [`docs/usage.md`](docs/usage.md#install-vx) for custom install paths.

### Upstream Benchmarks (Qwen3.6-35B-A3B on MacBook Air M4 32 GB)

Measured upstream against `llama.cpp` `b1b770d` (batch 1, greedy decoding, 512 generated tokens across 12 held-out code prompts; geometric mean of 3 runs per prompt):

| Decoding | qwen-vx | llama.cpp | Ratio | qwen-vx faster on |
| --- | ---: | ---: | ---: | ---: |
| Without drafts | 44.8 tok/s | 38.3 tok/s | 1.17× | 12 of 12 prompts |
| MTP drafts: `--mtp 3,5 --draft 11` vs `draft-mtp` (3 tokens) | 71.2 tok/s | 58.5 tok/s | 1.22× | 12 of 12 prompts |
| Context drafts: `--draft 11` vs `ngram-mod` | 56.3 tok/s | 46.0 tok/s | 1.22× | 11 of 12 prompts |

Full methodology and logs are in [`docs/benchmarks/2026-11-25-qwen36-m4-mtp/`](docs/benchmarks/2026-11-25-qwen36-m4-mtp/README.md).

---

## Documentation

| File | Contents |
| --- | --- |
| [`docs/usage.md`](docs/usage.md) | Upstream installation, dense and 30B models, sessions, prompt cache, scripts, and tests. |
| [`docs/weights.md`](docs/weights.md) | FP8, `Q4_0`, and 6-bit formats, importance matrices, and perplexity. |
| [`docs/internals.md`](docs/internals.md) | Chunked prefill, long-context attention, and the in-Vx tokenizer. |
| [`docs/checks.md`](docs/checks.md) | Reference verification against NumPy and MLX. |
| [`docs/optimizations.md`](docs/optimizations.md) | Optimization journal and measurements. |
| [`docs/benchmarks/`](docs/benchmarks) | Upstream benchmark runs, logs, and scripts. |
| [`docs/vx-guides/`](docs/vx-guides) | System prompts for writing Vx with Qwen3-Coder. |
| [`examples/`](examples/README.md) | Generated Rust, C++, and Python examples with verification scripts. |

Upstream roadmap and milestones live in [`vx-lang/qwen-vx#5`](https://github.com/vx-lang/qwen-vx/issues/5).
