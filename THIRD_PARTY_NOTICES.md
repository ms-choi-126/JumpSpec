# Third-party notices

## SpecForge

`src/jumpspec/model/refinement_head.py`, `speculative/jumpspec_head.py` in `integrations/sglang/jumpspec.patch` and
`spec_decode/jumpspec/head.py` in `integrations/vllm/jumpspec.patch` contain modified code from [SpecForge](https://github.com/sgl-project/SpecForge).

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

## Tencent

`speculative/jumpspec_head.py` in `integrations/sglang/jumpspec.patch` and `spec_decode/jumpspec/head.py` in
`integrations/vllm/jumpspec.patch` contain modified code, Copyright (C) 2026 Tencent, licensed under the
[Apache License, Version 2.0](src/jumpspec/model/fla/LICENSE-APACHE-2.0).

## Qwen3.8-27B configuration

`tests/data/qwen38_27b_37561816_config.json` is the configuration file of [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
licensed under the Apache License, Version 2.0.
