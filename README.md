# Large language models on AMD MI100 cards

Setup, start scripts and measured speed for current open models on four AMD Instinct MI100 (gfx908) with vLLM. The test system is a Lenovo ThinkStation P620 with a bolt-on chassis for the cards ([design files](hardware/README.md)).

Upstream vLLM does not support the MI100. The code is in the fork [vllm-gfx908](https://github.com/btbtyler09/vllm-gfx908), the ready image is at [btbtyler09/vllm-rocm-gfx908](https://hub.docker.com/r/btbtyler09/vllm-rocm-gfx908) on Docker Hub.

## Current models

Speed in tokens per second, all four cards together, 150 W per card unless a line says otherwise.

| Model | Start script | Image | Context per request | 1 user | 32 users | Report |
|---|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B, INT4 | [serve_muse_glimmer_1_5.sh](scripts/serve_muse_glimmer_1_5.sh) | `1.1.0` | 524,288 | 51 | 452 | [12 tiers](Model_Reports/benchmark_Muse-Glimmer-1.5-30B-INT4_12tier.md) |
| Mistral 5 Nano 95B MoE, 4-bit | [serve_mistral_5_nano.sh](scripts/serve_mistral_5_nano.sh) | `1.1.0` | 524,288 | 82 | 491 | [12 tiers](Model_Reports/benchmark_Mistral-5-Nano-95B-A7B_12tier.md) |
| Qwen4-35B-A3B, GPTQ 8-bit | [serve_qwen4_35b_a3b.sh](scripts/serve_qwen4_35b_a3b.sh) | `1.1.0` | 32,768 (65,536 without MTP) | 98 | 564 (717 without MTP) | [MTP](Model_Reports/benchmark_Qwen4-35B-A3B-GPTQ-8bit_mtp_12tier.md), [no MTP](Model_Reports/benchmark_Qwen4-35B-A3B-GPTQ-8bit_12tier.md) |
| Qwen4-35B-A3B, GPTQ 4-bit | the same with `QUANT=w4` | `1.1.0` | 32,768 (65,536 without MTP) | 101 | 540 (667 without MTP) | [MTP](Model_Reports/benchmark_Qwen4-35B-A3B-GPTQ-4bit_mtp_12tier.md), [no MTP](Model_Reports/benchmark_Qwen4-35B-A3B-GPTQ-4bit_12tier.md) |
| Qwen3.8-Flash-Next 180B MoE, GPTQ 4-bit | [serve_qwen38_flash_next_mtp.sh](scripts/serve_qwen38_flash_next_mtp.sh), [without MTP](scripts/serve_qwen38_flash_next.sh) | older images, named in the scripts | 32,768 | 101 | 499 | [150 W, no MTP](Model_Reports/benchmark_Qwen3.8-Flash-Next-GPTQ-4bit_150W.md), [MTP at 200 W](Model_Reports/benchmark_Qwen3.8-Flash-Next-GPTQ-4bit_mtp_12tier.md) |

Glimmer, Nano and the 8-bit Qwen4 are checked with image `1.1.0`: text, a tool call, long conversations, and a picture for Glimmer and Qwen4. The 4-bit Qwen4 has not been started with it yet.

The Qwen4 reports were measured with the image `v0.35.0rc0.dev-qwen4-r7rc5-serve`. Each report names its image and the exact start command.

MTP is speculative decoding with the model's own draft layer. In the Qwen4 reports it is faster with MTP up to 8 users at once, and faster without it from 16 users up. The script starts with MTP; `MTP=0` switches it off.

## Start a model

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4
scripts/serve_muse_glimmer_1_5.sh
```

Each script starts one container with all cards and serves an OpenAI-compatible API on port 8000. The server has no password, so keep it inside your own network. Set `PORT`, `MODEL` (a local folder) or `HF_CACHE` in front of the command if you need other values. The first start compiles kernels and takes several minutes longer than later ones.

You need ROCm's kernel driver on the host, Docker, and four MI100 with 32 GB. Highest memory use in the computer, file cache included: Glimmer 52 GB, Nano 80 GB, Qwen4 105 GB (while it starts; about 70 GB after that). Set the power limit with `rocm-smi --setpoweroverdrive 150`; more than 200 W brings little ([measurements](Model_Reports/README.md)).

## Important for older images: switch prefix caching off

Some models keep a running state beside the normal cache: Qwen4, Qwen3.8-Flash-Next, Qwen3.6, Qwen3.5 and Qwen3-Coder-Next. With all images before `1.1.0`, a later request could get a wrong saved state of the same text. The answer can then be wrong without any error message.

Start these models with `--no-enable-prefix-caching` on every image before `1.1.0`. The Flash-Next scripts here have this option. `--block-size 32`, an earlier advice, is not enough. Image `1.1.0` has the repair.

## Images

| Tag | For |
|---|---|
| `1.1.0`, `latest` | Muse Glimmer 1.5, Mistral 5 Nano, Qwen4 |
| `v0.35.0rc0.dev-qwen4-r7rc5-serve` | Qwen4 only |
| `v0.28.0rc10.dev-q38fn-mtp` | Qwen3.8-Flash-Next with MTP |
| `v0.28.0rc9.dev-q38fn` | Qwen3.8-Flash-Next without MTP |
| all other tags | older models, kept for people who still use them |

## Also here

- [Model_Reports](Model_Reports/README.md): all reports, with the older models in `archive/`.
- [BenchAndReport.py](BenchAndReport.py): the benchmark behind the reports.
- [skills](skills/README.md): MI100 notes for AMD's agent skills.
- [Front page until December 2026](docs/archive/README_until_2026-12.md): older models, images and the long history.
