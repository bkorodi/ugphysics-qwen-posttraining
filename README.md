# Undergraduate physics reasoning with Qwen3.5-2B

**Single-GPU reasoning distillation, verifiable-reward fine-tuning, and a two-judge evaluation audit.** I fine-tuned Qwen3.5-2B on teacher-generated undergraduate physics reasoning, then continued training with group relative policy optimization (GRPO) and a structured answer checker. The main experiment uses the same 500 UGPhysics questions for all checkpoints.

| Model | UGPhysics, Claude blind review | MATH500 | ARC-Challenge |
| --- | ---: | ---: | ---: |
| Released, thinking on | 148/500 | 285/500 | 375/500 |
| Rank-64 reasoning SFT, thinking on | 180/500 | 384/500 | 446/500 |
| SFT + full-strength GRPO, thinking on | 190/500 | 369/500 | 442/500 |

The blind review found a clear gain after supervised fine-tuning (SFT). The additional GRPO gain was smaller and paired with a drop on MATH500. The tested second epoch of GRPO lowered the UGPhysics score, and the earlier answer-only SFT run had higher validation loss after epoch 2. The reasoning-trace SFT runs lasted one epoch. The released thinking-off and thinking-on runs scored 146/500 and 148/500 under the blind review, despite a much larger gap in the earlier grading pipeline. Those saved runs used different inference settings.

## Run the released adapters

**Hugging Face** · [Rank-16 SFT](https://huggingface.co/bkorodi/qwen35-2b-physics-sft-r16) · [Rank-64 SFT](https://huggingface.co/bkorodi/qwen35-2b-physics-sft-r64) · [Epoch-1 GRPO](https://huggingface.co/bkorodi/qwen35-2b-physics-grpo-epoch1) · [Training corpus](https://huggingface.co/datasets/bkorodi/undergraduate-physics-reasoning-corpus)

Follow the [inference guide](inference/README.md) to merge the adapters into the pinned Qwen3.5-2B base and run a text prompt locally.

## Reproduce the tables

From this folder, with Python 3.10 or later:

```sh
python reproduction/summarize.py
```

The command uses only the Python standard library and the included per-question grade records. It regenerates the score tables, paired win/loss counts, exact paired tests, and agreement counts. Use `--benchmark ugphysics`, `transfer`, `variants`, or `strengths` for a single section.

- [Technical report](TECHNICAL_REPORT.md) explains the experiment, strength sweeps, grading disagreements, and limitations.
- [Data and provenance](data/README.md) documents corpus generation, benchmark records, and score denominators.
- [Run settings](configs/) contains the GRPO configurations, model identities, and evaluation protocol.
- [Training source](training_source/README.md) contains selected SFT and GRPO implementation files and the structured reward checker. The original training runs require external model files and project-specific inputs.

## AI assistance

AI assisted both the work and the writing of this report. DeepSeek generated teacher reasoning and worked solutions. OpenAI Codex and Anthropic Claude assisted with coding, experiment analysis, answer review, and documentation. Claude performed the blind second grading pass. Codex helped draft and edit the report. The judgment scores are AI-assisted assessments of saved model responses, with no human adjudication study.
