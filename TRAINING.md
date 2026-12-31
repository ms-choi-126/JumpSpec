# Train an adapter for Qwen3.8-27B

The target stays frozen. Training fits a LoRA adapter on its final 32 layers, one start embedding per draft slot, a
low-rank projection of the bonus token, and a small refinement head.

## Install

```bash
pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.13.0
pip install -e .
```

This needs Python 3.12 or later. The recipe was run with torch 2.13.0 (CUDA 13.0) and Triton 3.7.1. Other versions start with a warning.
The kernels for Gated DeltaNet are included, so SGLang is not needed for training.

## 1. Build the corpus

Training uses the target's own greedy answers, about 600K conversations of at most 4,096 tokens.
Our corpus is not published here. These steps build one from your prompts.

Write one prompt per line. `category` is `chat`, `stem`, `math` or `code`:

```json
{"id": "a-1", "category": "math", "conversations": [{"role": "user", "content": "What is 17 * 23?"}]}
```

```bash
pip install -e ".[generate]"          # vLLM, in its own environment
SNAP=/path/to/Qwen3.8-27B             # revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0

# answers of the target, one process per GPU
python -m jumpspec.train.gen_corpus plan --prompts prompts.jsonl --out-dir gen --shards 4
CUDA_VISIBLE_DEVICES=0 python -m jumpspec.train.gen_corpus generate --input gen/in-0.jsonl --output gen/out-0.jsonl --model $SNAP
# the same for in-1, in-2 and in-3 on the other GPUs

# tokenize, filter and split
python -m jumpspec.train.prepare_data --out prepared --snapshot $SNAP --extra-gen gen/out-*.jsonl
# remove duplicates and balance chat, STEM, math and code
python -m jumpspec.train.corpus600k prepared --out DATA
```

`plan` needs a new folder, and `prepare_data` needs the output of every shard. An interrupted `generate` continues with
`--resume`. The last step stops below 590,000 rows. For a smaller corpus set `--min-rows`, and `--heldout-rows` in
`prepare_data` (2,000 by default). Keep `DATA`: a run only continues on the build it started with, not on a second build
of the same rows. Training needs at least 6,432 usable rows (`epoch.usable_rows` in `DATA/manifest.json`), because the
learning rate warms up over 200 steps. The description at the top of each file gives every rule.

## 2. Train

```bash
export RUN=/path/to/output
SNAP=/path/to/Qwen3.8-27B DATA=/path/to/DATA bash train.sh configs
bash train.sh smoke        # 20 steps
bash train.sh epoch1
bash train.sh epoch2_3
bash train.sh export       # writes RUN/adapter
```

Run the same command again after an interruption. It continues from the last checkpoint, saved every 250 steps, or from
the start if there is none yet. To move a run, copy the whole `RUN` folder. The corpus stays at the path the run was
configured with, so on another machine mount or link it there. `DATA=/new/DATA bash train.sh verify` hashes the training
shards of a copy, which a restart does only for the small files. It checks the copy and does not make the run use it.
The number of GPUs must divide 32, the batch size, and it may change between runs. `train.sh` lists the variables for
more than one node.

The settings are in `src/jumpspec/train/configs/qwen3.8-27b.json`. Each epoch follows one cosine cycle with a peak
learning rate of 2e-4. If the loss or the gradient norm rises sharply, the trainer returns to an earlier checkpoint
and continues at 0.7 times the learning rate. It stops after three such returns. Each checkpoint takes about 6 GB.

## 3. Serve

`RUN/adapter` is the folder that the SGLang integration reads (`integrations/sglang/jumpspec.patch`):

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.8-27B \
  --speculative-algorithm JUMPSPEC --jumpspec-adapter-path "$RUN/adapter"
```

## Tests

```bash
pip install -e ".[test]" && pytest
```

The tests run on a CPU with a small random model.
