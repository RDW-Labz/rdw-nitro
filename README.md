# Nitro-35B-A3B (R11)

![Nitro 35B-A3B R11](docs/assets/banner-nitro.gif)

**Nitro R11** is RDW Labz's 35B mixture-of-experts model (3B active) for coding, reasoning, vision, and robotics.

Weights are published on Hugging Face. This GitHub repository is a public overview: capabilities, headline results, licensing, and live demos.

- Model: [`RDWLabz/Nitro-35B-A3B-R11`](https://huggingface.co/RDWLabz/Nitro-35B-A3B-R11)
- Licensing and pricing: [https://rdwlabz.com/nitro](https://rdwlabz.com/nitro)

## Capabilities

- Coding and software-engineering assistance
- Mathematical and scientific reasoning
- Instruction following and general knowledge
- Image and video understanding
- Robotics, simulation, and interactive app generation

Context window: 262,144 tokens.

## Headline benchmark results

These figures are internal RDW Labz measurements on full public sets. They are not official leaderboard submissions.

| Benchmark | Score |
|---|---:|
| MATH-500 | 97.60% |
| GSM8K | 96.97% |
| HumanEval | 93.90% pass@1 |
| IFEval | 80.22% prompt-strict / 86.21% instruction-strict |
| GPQA Diamond | 71.21% greedy / 81.31% majority@8 |
| MMLU-Pro | 81.20% |
| MBPP | 80.20% pass@1 |
| LiveCodeBench v5 | 57.50% pass@1 |
| SWE-bench Verified | 86.20% (431 / 500) |
| AIME 2024 | 70.00% |
| AIME 2025 | 63.33% |
| MMMU validation | 62.44% |

A public speed measurement of 420.9 tok/s peak median decode was recorded on one NVIDIA GeForce RTX 5090.

## Try the live Spaces

| Space | What it does |
|---|---|
| [`RDWLabz/Nitro-35B-A3B-Demo`](https://huggingface.co/spaces/RDWLabz/Nitro-35B-A3B-Demo) | Live chat demo for Nitro-35B-A3B |
| [`RDWLabz/Nitro-Instant-App-Forge`](https://huggingface.co/spaces/RDWLabz/Nitro-Instant-App-Forge) | One-shot live HTML and Three.js apps and games |
| [`RDWLabz/Nitro-Robot-Studio`](https://huggingface.co/spaces/RDWLabz/Nitro-Robot-Studio) | Robot and drone design with 3D viewing, bill of materials, and URDF/USD export |
| [`RDWLabz/Nitro-Isaac-Sim-Copilot`](https://huggingface.co/spaces/RDWLabz/Nitro-Isaac-Sim-Copilot) | Natural language to URDF, OpenUSD, and NVIDIA Isaac Sim scripts |
| [`RDWLabz/Nitro-Game-Forge`](https://huggingface.co/spaces/RDWLabz/Nitro-Game-Forge) | Interactive game generation |

## Licensing and pricing

Licensing, commercial terms, and pricing are published at [https://rdwlabz.com/nitro](https://rdwlabz.com/nitro).

RDW Labz modifications are governed by the RDW Commercial License 1.0 in [`LICENSE`](LICENSE). Upstream portions remain under the Apache License 2.0; see [`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0) and [`NOTICE`](NOTICE).

## Attribution

Nitro-35B-A3B is a modified version of `Egzakta/Kvark-Sparkle-2.0-35B-A3B` (Apache-2.0), which is itself derived from `Qwen4-35B-A3B` by the Qwen Team, Alibaba Group (Apache-2.0). Full upstream notices are in [`NOTICE`](NOTICE).
