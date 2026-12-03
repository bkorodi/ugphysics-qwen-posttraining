# Training source

These selected files show the implementation used in the original single-GPU experiments. Run the repository's score-reproduction command for a self-contained CPU-only workflow.

| Directory | What to read |
| --- | --- |
| `sft/` | `train.py` contains prompt masking, the LoRA training loop, chunked cross-entropy, and optimizer checkpointing. `prepare.py` and `offline_bpe.py` document training-data preparation and tokenization. |
| `grpo/` | `train.py` coordinates rollout generation, reference scoring, and updates. `policy.py` implements policy scoring and gradients. `protocol.py` implements grouped rewards and provenance checks. `vllm_rollouts.py` and `vllm_worker_ext.py` connect the rollout engine to the updated adapters. |
| `reward/` | `reward_checker.py` implements the structured physics reward. Its CLI expects a compatible answer-key file. |

The training snapshot expects the original workspace layout, model revisions, local source inputs, and CUDA dependencies. The run-specific launchers, teacher corpus, training answer keys, and checkpoint weights are held outside this release. Use the [run settings](../configs/) and the report to interpret the archived code. The GRPO training reward is distinct from the UGPhysics benchmark rule checker.
