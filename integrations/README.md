# Serve with JumpSpec

JumpSpec runs in SGLang and vLLM for Qwen3.8-27B and the Qwen3 models. Both need one NVIDIA GPU per replica and an
unquantized bfloat16 target. The adapter sets the first draft layer and the block size. The adapters are trained and
measured with thinking turned off. Run the commands below from the root of this repository.

The commands use the drafter for Qwen3.8-27B. For Qwen3-4B, give `Qwen/Qwen3-4B` and `furiosa-ai/Qwen3-4B-JumpSpec`
instead. For an adapter that you trained, give the absolute path of its folder.

## SGLang

One command installs SGLang at commit `6d268728` with our patch, serves the target with and without the adapter, and
compares the greedy answers. It ends with `PASS_EXACT` if all are the same. Rounding in bfloat16 can also decide a near
tie differently: `PASS_WITHIN_TOLERANCE` means that some answers differ, but the target itself scores each of their
tokens as its best one or close to it. It needs git, [uv](https://docs.astral.sh/uv/), a C++ compiler and the CUDA 13
toolkit. If your default toolkit is older, set `CUDA_HOME` to CUDA 13 for the check and for the server.

```bash
bash integrations/sglang/check.sh --adapter furiosa-ai/Qwen3.8-27B-JumpSpec --model Qwen/Qwen3.8-27B
```

To start a server from the same installation:

```bash
source sglang-jumpspec-install/.venv/bin/activate
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.8-27B \
  --speculative-algorithm JUMPSPEC \
  --jumpspec-adapter-path furiosa-ai/Qwen3.8-27B-JumpSpec
```

On one 80 GB GPU, add `--mem-fraction-static 0.9 --max-mamba-cache-size 80` to serve Qwen3.8-27B with 16 concurrent
requests. The default cache size allows only 2.

## vLLM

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
  --speculative-config '{"method": "jumpspec", "model": "furiosa-ai/Qwen3.8-27B-JumpSpec"}'
```

Qwen3 targets do not need the flags on the second line.
