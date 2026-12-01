# Third-party notices

roofline's own code is under the MIT license in [LICENSE](LICENSE). That license does
**not** cover the files listed here.

## Model configs in `tests/fixtures`

Each test fixture holds a copy of a model's public `config.json`, used to check
roofline's parameter formulas. The copies are reformatted and wrapped with a reference
parameter count; the config values themselves are unchanged. Each file says where its
config came from. Every config remains under its own repo's license:

| File | Source | License |
|---|---|---|
| `gpt-oss-20b.json` | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | Apache-2.0, plus the [gpt-oss usage policy](licenses/gpt-oss-usage-policy.txt) |
| `gpt2.json` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | MIT, as listed on the model card (the repo has no license file) |
| `mistral-7b-v0_1.json` | [mistralai/Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1) | Apache-2.0 |
| `mixtral-8x7b-v0_1.json` | [mistralai/Mixtral-8x7B-v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) | Apache-2.0 |
| `olmo-2-1124-7b.json` | [allenai/OLMo-2-1124-7B](https://huggingface.co/allenai/OLMo-2-1124-7B) | Apache-2.0 |
| `olmoe-1b-7b-0924.json` | [allenai/OLMoE-1B-7B-0924](https://huggingface.co/allenai/OLMoE-1B-7B-0924) | Apache-2.0 |
| `phi-2.json` | [microsoft/phi-2](https://huggingface.co/microsoft/phi-2) | [MIT](licenses/MIT-Microsoft.txt), Copyright (c) Microsoft Corporation |
| `phi-3-mini-4k-instruct.json` | [microsoft/Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) | [MIT](licenses/MIT-Microsoft.txt), Copyright (c) Microsoft Corporation |
| `pythia-160m.json` | [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m) | Apache-2.0 |
| `qwen1_5-moe-a2_7b.json` | [Qwen/Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) | [Tongyi Qianwen License Agreement](licenses/Tongyi-Qianwen.txt) (see below) |
| `qwen2_5-0_5b.json` | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Apache-2.0, Copyright 2024 Alibaba Cloud |
| `qwen3-0_6b.json` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Apache-2.0, Copyright 2024 Alibaba Cloud |
| `qwen3-30b-a3b.json` | [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | Apache-2.0 |
| `smollm2-135m.json` | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Apache-2.0 |

The Apache License 2.0 text is in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).
Licenses were read from each repo's model card and license files.

### Qwen1.5-MoE-A2.7B

Tongyi Qianwen is licensed under the Tongyi Qianwen LICENSE AGREEMENT, Copyright (c)
Alibaba Cloud. All Rights Reserved.

The full agreement is in [licenses/Tongyi-Qianwen.txt](licenses/Tongyi-Qianwen.txt). It
has conditions and use restrictions of its own, which apply to that file.

## Earlier versions

Before this file was added, an earlier commit also included a copy of the
`deepseek-ai/DeepSeek-V3` config, under DeepSeek's licenses (MIT for code and the
DeepSeek License Agreement for the model). It has since been replaced by a hand-written
test config.
