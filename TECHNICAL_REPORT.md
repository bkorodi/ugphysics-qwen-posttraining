# Post-training a 2B model for undergraduate physics reasoning

**Balazs Korodi · December 2026 · Technical report**

## Abstract

I distilled worked undergraduate physics reasoning into Qwen3.5-2B and then investigated whether a small, verifiable-reward GRPO run could improve the resulting model. Each full training run used one rented RTX 5090. On a frozen 500-question English UGPhysics sample, a blind Claude review scored the released model with thinking enabled at 148 correct, the rank-64 supervised fine-tuning (SFT) checkpoint at 180, and the SFT checkpoint with full-strength GRPO at 190. The same SFT checkpoint improved MATH500 from 285 to 384 and ARC-Challenge from 375 to 446. Adding GRPO lowered those transfer scores to 369 and 442. The two AI-assisted physics reviews agreed on the direction of both post-training changes, but differed sharply on how many correct results could be recovered from the released model's capped reasoning-heavy answers. The included per-question grades reproduce the reported score tables and paired comparisons without a GPU.

**AI assistance.** AI assisted both the research work and the report writing. DeepSeek generated teacher reasoning and worked solutions. OpenAI Codex and Anthropic Claude helped with implementation, analysis, model-answer grading, and documentation. Claude performed the blind second grading pass. Codex helped draft and edit this report. The physics grades discussed below come from model-assisted reviews.

## 1. Question and experimental design

The project asks two practical questions. Can a 2B model improve on undergraduate physics after training on a few thousand teacher solutions? Does an additional, small GRPO run improve performance beyond that SFT checkpoint? The experiments also expose a measurement problem. A model can derive the right physical result yet miss the requested final-answer format, and a parser can accept a number that is wrong in context. I therefore preserve three UGPhysics score series: the strict rule checker, the earlier AI-assisted review, and a later blind review by Claude.

The student starts from the released [Qwen3.5-2B checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B), with model revision pinned in the evaluation manifest. The study follows the general practice of distilling reasoning traces into a smaller model [1] and uses GRPO [2] for the second stage. The benchmark suite covers undergraduate physics [3], competition mathematics [4], and general science questions [5]. The main before-and-after comparisons use the thinking-on inference configuration. A historical thinking-off run gives an additional reference point.

## 2. Training

### Reasoning distillation

The SFT corpus started with a 1,000-problem pilot in which DeepSeek drafted the questions and solved them in separate requests. Subsequent batches primarily used OpenAI Codex to draft questions by curriculum subtopic, with DeepSeek providing the worked solutions. Later solver batches used the DeepSeek API model ID `deepseek-flash`. The question-drafting pipeline used normalized text and nearest-neighbor text similarity to flag potential duplicates for review. The accepted pool covered 40 topics and included 1,250 routine, 3,250 standard, and 501 challenging problems.

The solver prompts requested a worked solution and a labeled final answer. The automated checks flagged truncated responses, missing information, and missing final-answer blocks. Failed items were retried or left out. These checks assessed completeness and formatting, and the solutions can still contain physics errors. For reasoning SFT, the data pipeline joined the saved teacher reasoning and worked solutions to their original prompts and excluded 160 sequences longer than 8,192 tokens. The resulting split contained 4,765 training examples and 76 validation examples. All 81 questions in the original held-out split remained excluded from training. The supervised target included the teacher reasoning, closing thinking delimiter, worked solution, and end token. The user prompt and template prefix were masked in the loss.

The rank-64 run kept the released model frozen in BF16 and trained text-linear LoRA adapters at rank 64 and alpha 128. It used one epoch, batch size one with two-example accumulation, an 8-bit AdamW optimizer, learning rate peaking at 1e-4, and a cosine schedule with five warmup updates. The vocabulary projection and cross-entropy were evaluated in 256-position chunks. The optimizer loop took about 2.23 hours over 2,383 updates. Validation loss fell from 1.498 to 0.922 in the rank-64 configuration. The SFT model used for the main evaluation merged the learned delta at 0.5 strength. A rank-16 reasoning SFT configuration was also evaluated on MATH500 and ARC-Challenge.

An earlier answer-only SFT run tested two epochs. On the same 81 held-out examples, validation loss rose from 0.4976 after epoch 1 to 0.5053 after epoch 2, so epoch 1 was preferred for that run. The later reasoning-trace SFT runs ended after epoch 1. This earlier result gives no second-epoch comparison for the reasoning-trace checkpoints.

### Verifiable-reward fine-tuning

GRPO began from the frozen rank-64 SFT merge and used that same policy as the KL reference. A fresh rank-16 adapter with alpha 32 received the GRPO updates. The GRPO training set selected 500 problems from the solved pool, with 200 routine and 300 standard problems. The selection was audited and each problem received a structured answer key. Of the 500 GRPO question IDs, 496 also appeared in the SFT training split and four had been excluded from SFT by the token limit. None belonged to the original SFT holdout. Each problem produced four sampled completions, and four problem groups contributed to one optimizer update. A full pass therefore contained 2,000 sampled rollouts and 125 updates.

Each prompt supplied a question-specific structured answer template. The reward checker required all requested fields and checked numerical tolerances, compatible units, symbolic forms, vectors, and choices as appropriate. A completion received reward 1 when its entire structured answer passed and 0 otherwise. Advantages were centered and normalized within the four-response group. With equal rewards, the group contributed zero relative reward advantage. The trainer used a KL coefficient of 0.02 and peak learning rate of 1e-5, with five warmup updates and cosine decay. vLLM generated the rollouts and the trainer performed policy and reference scoring using the saved completion tokens.

| Training variant | Thinking / answer cap | Reward rate | Mixed-reward groups | Update time |
| --- | ---: | ---: | ---: | ---: |
| Long caps, epoch 1 | 8,192 / 4,096 | 53.95% | 246/500 | 4.35 h |
| Short caps with flash-linear-attention kernels, epoch 1 | 4,096 / 2,048 | 48.35% | 216/500 | 1.41 h |
| Short caps with flash-linear-attention kernels, epoch 2 | 4,096 / 2,048 | 49.20% | 218/500 | 1.40 h |

The short-cap run also used a different kernel setup and larger scoring chunks, so the observed threefold runtime difference combines several changes. Epoch 2 continued the adapter and optimizer moments with a new shuffle and a restarted learning-rate cycle. The second epoch therefore combines longer training with the effects of that restart.

## 3. Evaluation

The physics benchmark uses one frozen set of 500 English UGPhysics questions with the same question IDs in all four headline conditions. The three thinking-on conditions used BF16 vLLM on an RTX 5090. Evaluation sampled one response per question with temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, and a seed derived from the question index. The runner used an 8,192-token reasoning budget followed by a 4,096-token answer budget, inserting a reasoning closure when the reasoning cap was reached. This evaluation budget was also used for the short-cap GRPO checkpoints. The historical released thinking-off condition used llama.cpp Q8_0, greedy decoding, its own prompt, and a 4,096-token total output cap.

The strict physics score uses answer extraction and the benchmark's rule checker. The earlier review mixed rule-based checks and AI-assisted reading, with different extraction and review paths across some configurations. The second review used Claude Sonnet 5.5 on all 2,000 anonymized saved responses. It compared the original problem, reference, and visible answer under a shared rubric. A clear correct result in the worked text could count even without a valid final box. Genuine ambiguity could earn an unscorable verdict. The blind verdicts were saved before joining the model mapping and earlier grades.

Claude used a full-read path for 480 responses, a compact pass for 733, and an expanded second pass for 787. The compact pass focused on the final-answer evidence. The second pass exposed more of the answer and reference for difficult cases. The blind workflow treated text following the first closing thinking marker as visible. An extra closure was flagged for later analysis.

MATH500 uses the 500-item test split and checks extracted boxed expressions with normalized exact match or Math Verify. ARC-Challenge uses a fixed 500-item test subset sampled with seed 42 and grades the final explicit choice. Missing or ambiguous outputs count as incorrect in both transfer evaluations.

## 4. Results

### Undergraduate physics

| Model | Strict rule | Earlier AI-assisted review | Claude blind review | Claude common scorable subset |
| --- | ---: | ---: | ---: | ---: |
| Released, thinking off | 79/500 | 138/479 | 146/500 | 146/475 |
| Released, thinking on | 43/500 | 89/500 | 148/500 | 148/475 |
| Rank-64 SFT at 0.5, thinking on | 100/500 | 166/500 | 180/500 | 179/475 |
| SFT + FLA GRPO epoch 1 at 1.0, thinking on | 110/500 | 185/500 | 190/500 | 189/475 |

The 479-response denominator for the earlier thinking-off score reflects 21 missing prior verdicts. The blind review covered all four arms and flagged 45 responses as unscorable. The last column restricts all four scores to the same 475 scorable questions.

For each pair of models, a win means the later model got a question right that the earlier model got wrong. On mutually scorable questions, Claude recorded 62 SFT wins and 31 losses versus the released thinking-on model (481 pairs, exact two-sided paired p = 0.0017). GRPO added 50 wins and 40 losses versus SFT (484 pairs, p = 0.34). On those same 484 questions, the earlier review scored SFT and GRPO at 163 and 183 correct. The gain after SFT is the stronger result. The GRPO gain has the same sign under both reviews, with greater uncertainty around its size.

The earlier review scored long-cap GRPO epoch 1 at 183/500. Continuing the short-cap FLA run for a second epoch raised the observed training reward rate from 48.35% to 49.20%, but UGPhysics scores declined. The earlier review went from 185/500 to 179/500, and the strict rule score went from 110/500 to 94/500. The extra epoch provided no observed UGPhysics benefit in this run. The long-cap and second-epoch variants lack the blind second review.

### Adapter-strength sweep

A supplementary thinking-on experiment varied the inference-time multiplier on the same rank-16 SFT adapter. The 4K rows share the frozen UGPhysics questions, prompts, sampling, and output budgets. The rank-64 result is included as a comparison checkpoint. Each score and cap count is out of 500.

| SFT adapter | Strength | Strict rule | Earlier AI-assisted review | Answer-cap hits |
| --- | ---: | ---: | ---: | ---: |
| Rank 16 | 0.25 | 53 | 99 | 421 |
| Rank 16 | 0.50 | 104 | 168 | 177 |
| Rank 16 | 0.75 | 75 | 151 | 114 |
| Rank 64 | 0.50 | 100 | 166 | 153 |

The rank-16 adapter scored highest at 0.50 among the three tested strengths. Increasing strength from 0.50 to 0.75 reduced cap hits while also reducing reviewed accuracy, so fewer cap hits did not track higher accuracy across the sweep. The two half-strength SFT adapters scored 168 and 166 on UGPhysics under the earlier review. The rank-64 model scored higher on the two transfer benchmarks below and was selected as the GRPO starting checkpoint. Only that rank-64 arm received the blind second review.

An earlier evaluation used a 2,048-token answer cap. The released thinking-on model scored 71/500, and the full-strength rank-16 and rank-64 SFT adapters scored 108/500 and 103/500. These results belong to their own evaluation setting. Comparing them with the 4K sweep would also change the output budget.

The GRPO strength comparison used the same rank-64 SFT merge at 0.50 in both arms. The earlier review scored the short-cap epoch-1 GRPO delta at 178/500 with a 0.50 multiplier and 185/500 with a 1.0 multiplier. The strict scores were 97/500 and 110/500. The documented multiplier controls the applied adapter delta at inference. It is distinct from the LoRA alpha-to-rank scale used in training.

### Transfer

| Model | MATH500 | ARC-Challenge |
| --- | ---: | ---: |
| Released, thinking off | 314/500 | 404/500 |
| Released, thinking on | 285/500 | 375/500 |
| Rank-16 reasoning SFT at 0.5 | 375/500 | 437/500 |
| Rank-64 reasoning SFT at 0.5 | 384/500 | 446/500 |
| Rank-64 SFT + FLA GRPO epoch 1 at 1.0 | 369/500 | 442/500 |

The rank-64 SFT checkpoint gained 99 questions on MATH500 and 71 on ARC-Challenge relative to released thinking-on. The full-strength GRPO checkpoint lost 15 MATH500 and four ARC-Challenge answers relative to SFT in net counts. The experiment used one sampled completion per question and a single training run for each main configuration.

## 5. What the grading disagreement shows

The reviews disagreed on 186 responses with a binary verdict from both. Claude credited 137 that the earlier review rejected, while the earlier review credited 49 Claude rejected. The released thinking-on condition accounts for 67 of the additional Claude credits, and 66 of those responses hit the answer cap. Fifty of the 67 had previously been recorded as having no extractable answer. On the 460 questions comparable across both released configurations and both reviews, Claude found 142 correct in each configuration. The earlier review found 137 correct with thinking off and 86 with thinking on. This result concerns the two saved configurations, including their different precision, prompts, sampling, and budget.

Three individual cases illustrate the mechanisms:

- **Q160, released thinking on.** The visible work gives the electric field of an infinite charged plate with the correct magnitude and direction on each side. The answer runs into the cap while discussing output format. Claude credits the physics in the worked text.
- **Q2259, SFT and GRPO.** The worked reference for the average power carried by a string wave uses ordinary frequency where angular frequency belongs. The model responses include the required factor of 2 pi before squaring. Claude credits both.
- **Q2050, GRPO.** The rigid-sphere scattering response prints the correct prefactor but attaches a spurious angular dependence to the differential cross section. The earlier review gave credit. Claude rejected the response, which is consistent with the isotropic classical result.

A higher count under the more permissive extraction policy can also include mistakes. On Q1429, Claude credited the correct Larmor frequency in the worked text even though the final box mislabeled the ordinary frequency as an angular frequency. Some UGPhysics items lack context or contain erroneous keys. These cases motivate publishing both grade series and documenting the disagreements alongside them. Independent expert audits have also reported reference and grading defects on physics benchmarks [6].

## 6. Limits and reproducibility

These conclusions describe one 2B checkpoint family and one frozen undergraduate physics sample. A score change can include better physics, better termination, or a more extractable answer format. The paired tests measure differences on saved responses. They do not account for variation across training seeds or fresh generations. The study has no blinded human adjudication, no matched second physics benchmark, and no systematic contamination study for teacher-generated training questions. MATH500 and ARC-Challenge provide transfer checks beyond UGPhysics. They have different tasks and evaluation rules.

The repository includes per-question grades, question IDs, execution metadata, the GRPO configurations, and selected training source. Run the CPU-only reproduction command in the README to regenerate the headline tables and paired counts. The [inference guide](inference/README.md) links to the public Hugging Face training corpus and adapter weights and explains how to merge the adapters and run generation. The original benchmark generations are held in the experiment archive.

## 7. Summary of results

- **Reasoning SFT produced the clearest gains.** Relative to the released thinking-on model, rank-64 SFT improved blind-reviewed UGPhysics from 148 to 180 out of 500, MATH500 from 285 to 384, and ARC-Challenge from 375 to 446.
- **One epoch of GRPO gave a smaller, less certain physics gain.** Blind-reviewed UGPhysics rose from 180 to 190 out of 500. On mutually scorable questions, GRPO won 50 and lost 40 (exact paired p = 0.34). MATH500 fell by 15 correct answers and ARC-Challenge fell by four.
- **A second pass through the data gave no observed benefit in the runs that tested it.** The earlier answer-only SFT run had higher validation loss in epoch 2. For short-cap GRPO, the earlier UGPhysics review fell from 185 to 179 out of 500 despite higher training reward in epoch 2. The reasoning-trace SFT runs lasted one epoch.
- **Grading changed the apparent thinking-mode comparison.** On the same 460 responses per released configuration, the blind review gave thinking off and on 142 correct each. The earlier review gave them 137 and 86. Correct results buried in capped worked solutions explain much of the disagreement, and the two released configurations differed in more than thinking mode.

## References

1. Guo et al. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), 2025.
2. Shao et al. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024.
3. Xu et al. [UGPhysics: A Comprehensive Benchmark for Undergraduate Physics Reasoning with Large Language Models](https://proceedings.mlr.press/v267/xu25ai.html), ICML 2025.
4. [HuggingFaceH4 MATH-500 test set](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
5. Clark et al. [Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457), 2018.
6. Ansari et al. [How Good Are Frontier Models at Physics? Expert Re-Grading Reveals Broken Evaluations and Near-Saturation of Leading Benchmarks](https://arxiv.org/abs/2609.13009), 2026.
