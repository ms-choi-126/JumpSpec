# Third-party notices

## DSpine training code in SpecForge

`src/jumpspec/model/refinement_head.py` adapts the refinement head of DSpine (`specforge/modeling/draft/dspine.py`, last changed
in commit `124937d` and since removed) from [SpecForge](https://github.com/sgl-project/SpecForge). So does
`spec_decode/jumpspec/head.py` in `integrations/vllm/jumpspec.patch`. Changes: the head runs once after the last draft layer, the
transfer codes are built from the target's own LM head, and the parts that JumpSpec does not use are removed.

```
MIT License

Copyright (c) 2025 sgl-project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Gated DeltaNet kernels

`src/jumpspec/model/fla/` contains modified code from flash-linear-attention and SGLang. The licenses and
the list of changes are in [NOTICE](src/jumpspec/model/fla/NOTICE).

## SGLang

`integrations/sglang/jumpspec.patch` contains and changes parts of [SGLang](https://github.com/sgl-project/sglang), licensed under the
[Apache License, Version 2.0](src/jumpspec/model/fla/LICENSE-APACHE-2.0).

## vLLM

`integrations/vllm/jumpspec.patch` contains and changes parts of [vLLM](https://github.com/vllm-project/vllm), licensed under the
[Apache License, Version 2.0](src/jumpspec/model/fla/LICENSE-APACHE-2.0).

## DSpine

The refinement head in `integrations/sglang/jumpspec.patch` (`speculative/jumpspec_head.py`) and in `integrations/vllm/jumpspec.patch`
(`spec_decode/jumpspec/head.py`) adapts the gated transition and its
scoring from [DSpine](https://github.com/Tencent/DSpine), Copyright (C) 2026 Tencent, licensed under the Apache License,
Version 2.0. Changes: the head runs once on the target's own final hidden states, and the token codes come from the
target's LM head. The license text is in `src/jumpspec/model/fla/LICENSE-APACHE-2.0`.

## Qwen3.8-27B configuration

`tests/data/qwen38_27b_37561816_config.json` is the configuration file of [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
licensed under the Apache License, Version 2.0.
