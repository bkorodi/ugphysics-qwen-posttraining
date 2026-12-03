# Data and provenance

The tables in this repository are derived from frozen evaluation records. The CSVs contain benchmark IDs, grades, and execution metadata. The original benchmark texts, worked solutions, and model completions are available through their original sources or the experiment workspace. The prepared SFT records and GRPO training problems are available in the [Hugging Face training corpus](https://huggingface.co/datasets/bkorodi/undergraduate-physics-reasoning-corpus).

| File | Rows | Contents |
| --- | ---: | --- |
| `ugphysics_grades.csv` | 2,000 | The same 500 UGPhysics questions across the four headline models, strict rule scores, earlier review, Claude blind verdicts, and generation metadata |
| `ugphysics_review_disagreements.csv` | 251 | 186 binary disagreements, 45 Claude-unscorable responses, and 21 missing earlier grades, with one response appearing in both of the last two groups |
| `ugphysics_sft_strength_grades.csv` | 3,500 | Earlier rule and review scores for the 4K SFT strength sweep and the historical 2K evaluation |
| `ugphysics_additional_variants.csv` | 1,500 | Strict and earlier reviewed grades for long-cap epoch 1, short-cap epoch 1 at half GRPO strength, and short-cap epoch 2 |
| `math500_grades.csv` | 2,500 | 500 MATH500 grades for each of five configurations |
| `arc_challenge_grades.csv` | 2,500 | Grades on the frozen 500-question ARC-Challenge subset for the same five configurations |
| `grpo_training_summary.json` | 3 runs | Native aggregate training logs for the three completed GRPO runs |

The SFT strength file records `adapter_strength`, `rank`, and the `answer_cap` in tokens. The 4K rank-16 arms and rank-64 half-strength arm share the frozen prompt manifest, generation settings, and question IDs. The 2K rows record a separate evaluation of the released thinking-on base and both full-strength SFT adapters. The 2K and 4K results use the earlier review. The blind Claude review covered the rank-64 at 0.50 as part of the main evaluation.

## Training corpus provenance

The initial question-writing pilot used DeepSeek. Codex drafted most later questions by subtopic, and DeepSeek generated the teacher reasoning and worked solutions. The accepted pool contained 5,001 problems across 40 topics, with 1,250 routine, 3,250 standard, and 501 challenging. The reasoning-SFT preprocessing retained 4,765 training and 76 validation records under its 8,192-token limit.

The GRPO pool reused 500 audited problems from the solved corpus, with 200 routine and 300 standard. By question ID, 496 were also in the SFT training split, and four were excluded from SFT for length. The report describes the generation and filtering process in more detail. [Technical report](../TECHNICAL_REPORT.md#2-training)

## Columns and denominators

UGPhysics model keys are `off` (released thinking off), `on` (released thinking on), `sft` (rank-64 reasoning SFT at 0.5), and `grpo` (the same SFT merge plus full-strength short-cap GRPO epoch 1). MATH500 and ARC-Challenge also include the rank-16 SFT model. Their off, on, SFT, and GRPO keys are `base_off`, `base_on`, `r64_on`, and `grpo_epoch1_full_on`.

Binary grade fields use 1 for correct and 0 for incorrect. An empty `earlier_correct` is a missing grade. Claude's blind verdicts are `correct`, `incorrect`, or `unscorable`. The headline blind score uses the full denominator of 500. The common-subset table uses the 475 questions Claude deemed scorable in all four arms. Paired comparisons exclude missing or unscorable grades for the relevant reviewer and model pair.

`blind_review_path` identifies Claude's full-read, compact first-pass, or expanded second-pass review. `thinking_end` indicates how the configured reasoning phase ended where the runner recorded that metadata. `stop_type` and `stop_reason` retain their original runner values. `multiple_closures` flags an extra `</think>` in the visible material. The follow-up notes in the disagreement table document selected source checks. These notes leave the original grades as recorded.

## Sources

- [UGPhysics benchmark paper](https://proceedings.mlr.press/v267/xu25ai.html) and [upstream benchmark](https://github.com/YangLabHKUST/UGPhysics)
- [MATH500 test set](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), revision `2343f79f3640c0f795bbf4e3234396cfe9266d0f`
- [AI2 ARC dataset](https://huggingface.co/datasets/allenai/ai2_arc), revision `16644173ab25fa007c815e3204a8b59a4034ba1b`. The 500 examples were sampled without replacement with seed 42 from the test rows sorted by ID.
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), revision `15852e8c16360a2fea060d615a32b45270f8a8fc`

`../configs/ugphysics_protocol.json` records the inference settings, checkpoint hashes, and Claude verdict freeze checksum from the archived experiment. The original verdict JSONL is private. The included CSVs support verification of the reported aggregates from the saved grades.
