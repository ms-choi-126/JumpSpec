# Train an adapter for Qwen3.8-27B

The target stays frozen. Training fits a LoRA adapter on its final 32 layers, one start embedding per draft slot, a
low-rank projection of the bonus token, and a small refinement head.

## Install

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0
pip install -e .
```

The recipe was run with torch 2.13.0 (CUDA 13.0) and Triton 3.7.1. Other versions start with a warning.
The kernels for Gated DeltaNet are included, so SGLang is not needed for training.

## 1. Build the corpus

Training uses the target's own greedy answers, about 600K conversations of at most 4,096 tokens.
Our corpus is not published here. These steps build one from your prompts.

```bash
# answers of the target (vLLM, one process per GPU)
python -m jumpspec.train.gen_corpus --help
# tokenize, filter and split
python -m jumpspec.train.prepare_data --help
# remove duplicates and balance chat, STEM, math and code
python -m jumpspec.train.corpus600k PREPARED_DIR --out DATA
```

The description at the top of each file gives the full command and every rule. `corpus600k` stops below 590,000 rows
unless `--min-rows` is set.

## 2. Train

```bash
export RUN=/path/to/output
SNAP=/path/to/Qwen3.8-27B DATA=/path/to/DATA bash train.sh configs
bash train.sh smoke        # 20 steps
bash train.sh epoch1
bash train.sh epoch2_3
bash train.sh export       # writes RUN/adapter
```

Run the same command again to continue an interrupted step. The number of GPUs must divide 32, the batch size, and it
may change between runs. `train.sh` lists the variables for more than one node.

The settings are in `src/jumpspec/train/configs/qwen3.8-27b.json`. Each epoch follows one cosine cycle with a peak
learning rate of 2e-4. If the loss or the gradient norm rises sharply, the trainer returns to an earlier checkpoint
and continues at 0.7 times the learning rate.

## 3. Serve

`RUN/adapter` is the folder that the SGLang integration reads (`sglang/jumpspec.patch`):

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.8-27B \
  --speculative-algorithm JUMPSPEC --jumpspec-adapter-path RUN/adapter
```

## Tests

```bash
pip install -e ".[test]" && pytest
```

The tests run on a CPU with a small random model.
