# JumpSpec: Pushing the Frontier of Speculative Decoding by Reusing the Target Model’s Upper Layers

<p align="center">
  <a href="https://minsik-choi.com/">Minsik Choi</a><sup>1,2*</sup>, <a href="https://mjbooo.github.io/">Minjae Lee</a><sup>1*</sup>, <a href="https://sites.google.com/view/kylemin">Kyle Min</a><sup>3</sup>, <a href="https://minseokim.org/">Minseo Kim</a><sup>4</sup>, <a href="https://seunghyukoh.com/">Seunghyuk Oh</a><sup>1</sup>, <a href="https://just1nseo.github.io/">Wooseok Seo</a><sup>1,5</sup>,<br>
  <a href="https://scholar.google.co.kr/citations?user=FKPOG1EAAAAJ">Donghoon Kim</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=Bk6pxR0AAAAJ&amp;hl=en">Younghyun Kim</a><sup>1</sup>, <a href="https://sites.google.com/view/younggeunkim">Young Geun Kim</a><sup>2</sup>, <a href="https://scholar.google.com/citations?user=Oyy8aDMAAAAJ&amp;hl=en">Hyung Il Koo</a><sup>1</sup>, <a href="https://wonjunn.github.io/">Wonjun Kang</a><sup>1†</sup>
</p>
<p align="center">
  <sup>1</sup>FuriosaAI, <sup>2</sup>Korea University, <sup>3</sup>Oracle, <sup>4</sup>University of California, Berkeley, <sup>5</sup>Yonsei University<br>
  <sup>*</sup>Equal contribution, <sup>†</sup>Corresponding author
</p>

<p align="center">
  <a href="https://ms-choi-126.github.io/JumpSpec/"><img alt="Project" src="https://img.shields.io/static/v1?label=Project&message=Page&color=blue&logo=github-pages"></a>
  <a href="https://ms-choi-126.github.io/JumpSpec/#demo"><img alt="Demo" src="https://img.shields.io/static/v1?label=Demo&message=Replay&color=e21500"></a>
  <a href="https://huggingface.co/furiosa-ai/Qwen3.8-27B-JumpSpec"><img alt="Drafters" src="https://img.shields.io/static/v1?label=Drafters&message=Hugging%20Face&color=ffd21e&logo=huggingface"></a>
</p>

> **Preview, all rights reserved.** This repository is public for review before the release. No license is granted
> yet: please do not copy, use or redistribute the code, text, figures or results without written permission. See
> [LICENSE](LICENSE).

## Overview

<p align="center">
  <img src="docs/assets/method.png" alt="One JumpSpec round. Verification runs all layers and yields the bonus token. Drafting starts from the midpoint state, jumps over the lower half and reuses the upper half with a low-rank adapter." width="100%">
</p>

JumpSpec drafts with the target model itself. Each round has two passes:

1. **Verify.** All layers check the drafted tokens, keep the ones the target agrees with, and add a bonus token.
2. **Draft.** The next block starts at the midpoint from the last accepted token's state and the bonus token. The upper
   half, with a low-rank adapter, drafts the whole block in one pass, and a small refinement head picks the tokens.

The draft pass reads the prefix from the KV cache that verification already filled. The unmodified target
verifies every token, so the output distribution stays the same. On Qwen3.8-27B, JumpSpec is 4.36× as fast as
autoregressive decoding, 6% faster than SoloSpec, the fastest baseline.

## Results

Mean speedup over autoregressive decoding on 11 benchmarks, with greedy decoding at batch size 1. Sampling, larger
batches and longer contexts are on the [project page](https://ms-choi-126.github.io/JumpSpec/#results).

**Qwen3.8-27B** on a GB300, against the publicly released drafters. Every method verifies in BF16:

| Method | Math | Code | Chat | Knowledge | Mean | Tokens per round |
|---|---:|---:|---:|---:|---:|---:|
| **JumpSpec** | **5.68×** | 4.45× | **3.17×** | **4.06×** | **4.36×** | 7.58 |
| SoloSpec | 5.24× | 4.26× | 3.02× | 3.80× | 4.10× | **9.62** |
| DSpine | 4.66× | **4.52×** | 2.69× | 3.29× | 3.83× | 5.95 |
| Uno-Half | 4.40× | 4.22× | 2.79× | 3.29× | 3.71× | 6.24 |
| EAGLE-4 | 4.38× | 4.11× | 2.84× | 3.34× | 3.70× | 6.00 |
| DSpark | 4.17× | 3.97× | 2.88× | 3.22× | 3.59× | 4.78 |
| DFlash 2 | 4.05× | 3.71× | 2.63× | 3.17× | 3.41× | 5.17 |
| MTP | 2.52× | 2.42× | 2.10× | 2.27× | 2.33× | 3.33 |

**JumpSpec across models and GPUs:**

| JumpSpec | H100 | H200 | B200 |
|---|---:|---:|---:|
| Qwen3-8B | 4.67× | 4.50× | 4.97× |
| Qwen3-4B | 4.12× | 4.09× | 4.48× |
| Llama-3.2-3B | 4.05× | 3.86× | 4.22× |

<details>
<summary><b>Qwen3-8B on an H200, against 12 baselines</b></summary>

Trained drafters use the same corpus for about one epoch, and DPara for one more.

| Method | Math | Code | Chat | Knowledge | Mean | Tokens per round |
|---|---:|---:|---:|---:|---:|---:|
| **JumpSpec** | **5.75×** | **4.83×** | **2.98×** | **4.44×** | **4.50×** | **6.98** |
| DSpine | 5.29× | 4.46× | 2.61× | 4.00× | 4.10× | 5.75 |
| DFlash 2 | 5.23× | 4.41× | 2.61× | 3.97× | 4.06× | 5.74 |
| DFlash | 4.74× | 4.04× | 2.48× | 3.65× | 3.74× | 4.85 |
| Domino | 4.66× | 3.99× | 2.36× | 3.54× | 3.65× | 5.44 |
| DSpark | 4.06× | 3.67× | 2.45× | 3.39× | 3.39× | 4.55 |
| FlexDraft | 3.98× | 3.30× | 2.18× | 3.07× | 3.14× | 4.33 |
| SoloSpec | 3.34× | 3.00× | 2.22× | 2.85× | 2.85× | 6.71 |
| DPara | 3.30× | 2.98× | 1.99× | 2.70× | 2.75× | 3.55 |
| EAGLE-3 | 3.25× | 2.80× | 1.94× | 2.63× | 2.66× | 5.27 |
| Gated-LoRA MTP | 2.46× | 2.16× | 1.34× | 1.93× | 1.97× | 3.94 |
| Lookahead | 1.63× | 1.44× | 1.30× | 1.58× | 1.48× | 2.32 |
| Spec. Streaming | 1.25× | 1.06× | 0.91× | 1.06× | 1.07× | 2.00 |

</details>

## Drafters

| Target | Draft layers | Training | Weights |
|---|---|---|---|
| Qwen3.8-27B | last 32 of 64 | 3 epochs | [furiosa-ai/Qwen3.8-27B-JumpSpec](https://huggingface.co/furiosa-ai/Qwen3.8-27B-JumpSpec) |
| Qwen3-4B | last 18 of 36 | 3 epochs | [furiosa-ai/Qwen3-4B-JumpSpec](https://huggingface.co/furiosa-ai/Qwen3-4B-JumpSpec) |

## Setup

You need one NVIDIA GPU, a driver for CUDA 13, the CUDA 13 toolkit, git, a C++ compiler and
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ms-choi-126/JumpSpec.git
cd JumpSpec
```

## Quickstart

Install SGLang with JumpSpec, and compare the answers and the speed with and without the drafter:

```bash
bash integrations/sglang/check.sh --adapter furiosa-ai/Qwen3.8-27B-JumpSpec --model Qwen/Qwen3.8-27B
```

Then start a server from the same installation:

```bash
source sglang-jumpspec-install/.venv/bin/activate
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B \
  --speculative-algorithm JUMPSPEC \
  --jumpspec-adapter-path furiosa-ai/Qwen3.8-27B-JumpSpec
```

The [serving guide](integrations/README.md) covers vLLM, GPU memory and the verdicts of the check.

> [!NOTE]
> Both integrations draft in bfloat16 and are slower than the results above, which use quantized draft weights.

## Training

Train an adapter on your own prompts. The [training guide](TRAINING.md) covers the corpus, the three-epoch recipe for
Qwen3.8-27B and the export to an adapter that SGLang and vLLM read.

```bash
bash train.sh configs      # with SNAP, DATA and RUN set
bash train.sh epoch1
bash train.sh epoch2_3
bash train.sh export       # writes RUN/adapter
```

## Repository layout

```text
src/jumpspec/model/      target model, draft pass and refinement head
src/jumpspec/train/      corpus, loss, trainer and export
train.sh                 training commands
integrations/sglang/     SGLang patch and its check
integrations/vllm/       vLLM patch
docs/                    project page
tests/                   tests, on a CPU with a small random model
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation

The paper and its BibTeX entry will be added with the arXiv release.

## License

Copyright © 2026 FuriosaAI. All rights reserved. The commands above describe the coming release and do not
grant permission to use the code. An open license will be announced with the release. Third-party code keeps its own
license, see [LICENSE](LICENSE).

## Acknowledgements

The Gated DeltaNet kernels come from
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) through
[SGLang](https://github.com/sgl-project/sglang), see [the third-party notices](THIRD_PARTY_NOTICES.md).

JumpSpec is a research project by [FuriosaAI](https://furiosa.ai).
