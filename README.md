<p align="center">
  <a href="https://ms-choi-126.github.io/JumpSpec/"><img src="docs/assets/readme-hero.png" alt="JumpSpec: Pushing the Frontier of Speculative Decoding by Reusing the Target Model’s Upper Layers" width="100%"></a>
</p>

<p align="center">
  <a href="https://ms-choi-126.github.io/JumpSpec/"><b>Project page</b></a> ·
  <a href="#results">Results</a> ·
  <a href="#serve">Serve</a> ·
  <a href="TRAINING.md">Train</a>
</p>

> **Preview, all rights reserved.** This repository is public for review before the release, and numbers are not
> final. No license is granted yet: please do not copy, use or redistribute the code, text, figures or results without
> written permission. See [LICENSE](LICENSE).

JumpSpec is a speculative decoding method that reuses the frozen target model to draft. A low-rank adapter lets the last
half of the target's layers draft a block of tokens in parallel, reading the prefix from the key–value cache that
verification already filled. No separate draft model is trained, and the unmodified target verifies every token, so the
output distribution stays the same.

- **Fast on Qwen3.8-27B.** A mean speedup of 4.36× over autoregressive decoding, 14% higher than the 3.83× of DSpine,
  the fastest baseline, with greedy decoding on a GB300.
- **Fast across models.** 3.86–4.97× the speed of autoregressive decoding over 11 benchmarks, and the fastest method in
  all nine pairings of three smaller models and three GPUs with greedy decoding.
- **More tokens per round.** 21% more than DSpine, the fastest baseline, on Qwen3-8B.
- **Cheap to draft.** Jumping over the first half cuts forward time per draft token by 46% on Qwen3-4B,
  relative to drafting with all layers.

## How it works

1. **Verify.** The target scores the drafted tokens through all of its layers.
2. **Accept.** It keeps the drafts it agrees with and adds one token of its own, the bonus token.
3. **Start from the middle.** The next block starts from the middle-layer state of the last accepted token, plus the
   bonus token.
4. **Draft.** The remaining layers run once with the adapter and draft the whole block in parallel. A small head then
   rescores the top candidates so that neighboring tokens fit together.

Attention layers read the prefix from the target's own key–value cache. On Qwen3.8-27B, recurrent layers read the state
left by verification.

## Results

Mean speedup over autoregressive decoding in the same engine, with greedy decoding at batch size 1 on 11 benchmarks.

**Qwen3.8-27B**, GB300. The baselines are the publicly released drafters.

| Method | Math | Code | Chat | Knowledge | Mean | Tokens per round |
|---|---:|---:|---:|---:|---:|---:|
| **JumpSpec** | **5.68×** | 4.45× | **3.17×** | **4.06×** | **4.36×** | **7.58** |
| DSpine | 4.66× | **4.52×** | 2.69× | 3.29× | 3.83× | 5.95 |
| EAGLE-4 | 4.38× | 4.11× | 2.84× | 3.34× | 3.70× | 6.00 |
| DSpark | 4.17× | 3.97× | 2.88× | 3.22× | 3.59× | 4.78 |
| DFlash 2 | 4.05× | 3.71× | 2.63× | 3.17× | 3.41× | 5.17 |
| SoloSpec | 3.69× | 2.90× | 2.16× | 2.77× | 2.89× | – |
| MTP | 2.52× | 2.42× | 2.10× | 2.27× | 2.33× | 3.33 |

**Qwen3-8B**, H200. Trained drafters use the same corpus for about one epoch, and DPara for one more.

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

**Across models and GPUs**

| JumpSpec | H100 | H200 | B200 |
|---|---:|---:|---:|
| Qwen3-8B | 4.67× | 4.50× | 4.97× |
| Qwen3-4B | 4.12× | 4.09× | 4.48× |
| Llama-3.2-3B | 4.05× | 3.86× | 4.22× |

Sampling, larger batches and longer contexts are on the
[project page](https://ms-choi-126.github.io/JumpSpec/#results).

## Drafters

| Target | Draft layers | Training | Weights |
|---|---|---|---|
| Qwen3.8-27B | last 32 of 64 | 3 epochs | With the release |
| Qwen3-4B | last 18 of 36 | 3 epochs | With the release |
| Qwen3-8B | last 18 of 36 | – | Planned |
| Llama-3.2-3B | last 14 of 28 | – | Planned |

## Serve

JumpSpec runs in SGLang and vLLM for Qwen3.8-27B and the Qwen3 models. Llama is not supported yet. Both need one NVIDIA
GPU per replica and an unquantized bfloat16 target. The adapter
sets the first draft layer and the block size. The adapters are trained and measured with thinking turned off. Both
integrations draft in bfloat16 and are slower than the results above, which use quantized draft weights.

### SGLang

One command installs SGLang at commit `6d268728` with our patch, serves the target with and without the adapter, and
compares the greedy answers. It ends with `PASS_EXACT` if all are the same. Rounding in bfloat16 can also decide a near
tie differently: `PASS_WITHIN_TOLERANCE` means that some answers differ, but the target itself scores each of their
tokens as its best one or close to it. It needs git, [uv](https://docs.astral.sh/uv/), a C++ compiler and the CUDA 13
toolkit. If your default toolkit is older, set `CUDA_HOME` to CUDA 13 for the check and for the server.

```bash
git clone https://github.com/ms-choi-126/JumpSpec.git
cd JumpSpec
bash integrations/sglang/check.sh --adapter ADAPTER_DIR --model Qwen/Qwen3.8-27B
```

To start a server from the same installation:

```bash
source sglang-jumpspec-install/.venv/bin/activate
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B \
  --speculative-algorithm JUMPSPEC \
  --jumpspec-adapter-path ADAPTER_DIR
```

On one 80 GB GPU, add `--mem-fraction-static 0.9 --max-mamba-cache-size 80` to serve Qwen3.8-27B with 16 concurrent
requests. The default cache size allows only 2.

### vLLM

The patch is for vLLM commit `c5988891`. Its prebuilt wheel needs a driver for CUDA 13. On CUDA 12,
[build vLLM from source](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html).

```bash
C=c59888916aa64b177dce4c85593938e05574315a
git init vllm-jumpspec-install && cd vllm-jumpspec-install
git fetch --depth 1 https://github.com/vllm-project/vllm $C && git checkout FETCH_HEAD
git apply ../integrations/vllm/jumpspec.patch
uv venv -p 3.12 && source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT=$C SETUPTOOLS_SCM_PRETEND_VERSION=0.36.0rc1 \
  uv pip install -e . --torch-backend=auto

vllm serve Qwen/Qwen3.8-27B \
  --language-model-only --no-enable-prefix-caching --max-num-seqs 128 \
  --speculative-config '{"method": "jumpspec", "model": "ADAPTER_DIR"}'
```

Qwen3 targets do not need the flags on the second line.

## Train your own

[TRAINING.md](TRAINING.md) covers the corpus, the three-epoch recipe for Qwen3.8-27B and the export to an adapter that
SGLang reads.

```bash
pip install -e ".[test]"
pytest              # CPU, with a small random model
```

## Repository

| Path | Content |
|---|---|
| `src/jumpspec/model/` | Target model, draft pass and refinement head |
| `src/jumpspec/train/` | Corpus, loss, trainer and export |
| `train.sh` | Training commands |
| `integrations/sglang/` | SGLang integration and its check |
| `integrations/vllm/` | vLLM integration |
| `docs/` | Project page |
| `tests/` | Tests of the training code |

Still to come: the evaluation code and the training code for Qwen3-4B.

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
