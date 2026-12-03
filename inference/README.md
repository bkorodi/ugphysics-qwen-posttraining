# Download, merge, and run the model

The three Hugging Face model repos contain LoRA weights, their PEFT configs, and checkpoint manifests. The merge script downloads the published commits and checks the SHA-256 hashes before applying the adapters.

| Adapter | Hugging Face repository | Merge recipe |
| --- | --- | --- |
| Rank-16 SFT | [qwen35-2b-physics-sft-r16](https://huggingface.co/bkorodi/qwen35-2b-physics-sft-r16) | Apply at 0.50 to the pinned Qwen3.5-2B BF16 base |
| Rank-64 SFT | [qwen35-2b-physics-sft-r64](https://huggingface.co/bkorodi/qwen35-2b-physics-sft-r64) | Apply at 0.50 to the same BF16 base |
| Epoch-1 GRPO | [qwen35-2b-physics-grpo-epoch1](https://huggingface.co/bkorodi/qwen35-2b-physics-grpo-epoch1) | Merge rank-64 SFT at 0.50 first, then apply GRPO at 1.0 |

The upstream checkpoint is [Qwen/Qwen3.5-2B at revision `15852e8c`](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc). The three adapters and the [training corpus](https://huggingface.co/datasets/bkorodi/undergraduate-physics-reasoning-corpus) are public.

## Set up the environment

Use Python 3.11 or 3.12. From the repository root, install a [PyTorch build for your device](https://pytorch.org/get-started/locally/) and the remaining dependencies. A CPU build is sufficient for merging and can also run generation at lower speed.

```sh
python -m pip install -r inference/requirements.txt
```

## Merge an adapter

Choose a new output directory. These examples use one output directory per variant.

```sh
python inference/merge_adapters.py --variant sft-r16 --output checkpoints/sft-r16
python inference/merge_adapters.py --variant sft-r64 --output checkpoints/sft-r64
python inference/merge_adapters.py --variant grpo --output checkpoints/grpo
```

To reproduce the half-strength GRPO variant:

```sh
python inference/merge_adapters.py --variant grpo --strength 0.5 --output checkpoints/grpo-half
```

For GRPO, `--strength` changes only the GRPO multiplier. The preceding rank-64 SFT merge stays at 0.50. For an SFT-only variant, `--strength` changes that SFT adapter's multiplier. The merge computes each LoRA delta in FP32 using `strength × alpha / rank`, then casts the result back to the original BF16 tensor dtype after each stage. This preserves the intermediate BF16 rounding used in the original run. The script preserves the upstream model layout and writes a manifest with the input checksums, merge strengths, and final shard checksum. It reports agreement with the archived shard hash for rank-64 SFT at 0.50 and GRPO at 1.0 where a reference is available. In a Windows CPU smoke test with PyTorch 2.11, the GRPO merge matched the original merge implementation byte for byte on the same machine, while its shard hash differed from the archived evaluation shard. The merged checkpoint loaded in Transformers 5.5.4 and answered the pendulum example.

For an offline merge, add both `--base-dir <local-bf16-checkpoint>` and `--adapters-dir <local-adapters-parent>`. The adapter parent should contain subfolders with the Hugging Face repo names.

## Run a prompt

```sh
python inference/generate.py checkpoints/grpo "What is the period of a simple pendulum of length 1 m near Earth's surface?"
```

The example uses greedy decoding and thinking off. Add `--thinking` for Qwen's thinking mode, `--max-new-tokens 1024` for a larger generation budget, or `--device cpu` to select the CPU explicitly. By default the script chooses CUDA when PyTorch can access it. The example uses one output token budget. The reported UGPhysics evaluation used vLLM, sampled decoding, and separate thinking and answer caps as recorded in the [evaluation protocol](../configs/ugphysics_protocol.json).

See the [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B) for additional serving options.
