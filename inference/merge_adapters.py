"""Build a Qwen3.5-2B checkpoint from the project's published LoRA adapters."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

BASE_REPO = "Qwen/Qwen3.5-2B"
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
BASE_SHA256 = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
ADAPTERS = {
    "sft-r16": (
        "bkorodi/qwen35-2b-physics-sft-r16", "2eb6d8beafd5dca57de9cac61d50a86c77b39382",
        "859af825d74e84446e08d34748733a5815b778a90ecbe2cc7053638795806a43", 16, 32,
    ),
    "sft-r64": (
        "bkorodi/qwen35-2b-physics-sft-r64", "1a80f42cc87b9afdb81d81282003fa5738daa3c2",
        "2a2fcfe4a50592d672a91bc5e91f2d33da31597f735fbd5346fafbab453ac98d", 64, 128,
    ),
    "grpo": (
        "bkorodi/qwen35-2b-physics-grpo-epoch1", "da8ba09a99a1cb50f2bc6269f7f9023c027c9a42",
        "0e398cf8966b8660547642a9a6a56222163f5feffb8929d59fa10fbed468e9ae", 16, 32,
    ),
}
REFERENCE_MERGES = {
    ("sft-r64", 0.5): "0c37f92950428e95f2d95f3cd4055ebf09fbc085c9fa4d48addb7f4cc1016d4a",
    ("grpo", 1.0): "c6cff018e0c204cf5bfa27a1fb0fc0d5cf0fc8990ebad6257af6b2b106ffc9c4",
}
MODEL_FILES = (
    "config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
    "preprocessor_config.json", "video_preprocessor_config.json",
    "model.safetensors.index.json",
)
PREFIX = "base_model.model."
A_SUFFIX, B_SUFFIX = ".lora_A.weight", ".lora_B.weight"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def adapter_tensors(adapter):
    updates = {}
    for name in adapter.keys():
        if name.startswith(PREFIX) and name.endswith(A_SUFFIX):
            module = name[len(PREFIX):-len(A_SUFFIX)]
            updates[module + ".weight"] = (name, PREFIX + module + B_SUFFIX)
    if len(updates) != 186 or {name for pair in updates.values() for name in pair} != set(adapter.keys()):
        raise ValueError("Expected 186 complete LoRA A/B tensor pairs")
    return updates


def merge_tensors(base, layers):
    """Cast each LoRA merge back to its input dtype before the next merge."""
    base_names = set(base.keys())
    if any(updates.keys() - base_names for _, updates, _, _ in layers):
        raise ValueError("Adapter targets are missing from the base")
    tensors = {}
    for key in base.keys():
        weight = base.get_tensor(key)
        for adapter, updates, rank, scale in layers:
            pair = updates.get(key)
            if pair is None:
                continue
            a, b = (adapter.get_tensor(name).float() for name in pair)
            if a.shape[0] != rank or b.shape[1] != rank:
                raise ValueError(f"Unexpected adapter rank for {key}")
            delta = b @ a
            if delta.shape != weight.shape:
                raise ValueError(f"Adapter shape mismatch for {key}")
            weight = weight.float().add_(delta, alpha=scale).to(weight.dtype)
        tensors[key] = weight
    return tensors


def build(args, strength):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(6)
    base_dir = args.base_dir or Path(snapshot_download(
        BASE_REPO, revision=BASE_REVISION, allow_patterns=[*MODEL_FILES, "model.safetensors-*.safetensors"]
    ))
    index_file = base_dir / "model.safetensors.index.json"
    shards = set(json.loads(index_file.read_bytes())["weight_map"].values())
    if len(shards) != 1:
        raise ValueError("Expected the upstream checkpoint's original single shard")
    base_file = base_dir / shards.pop()
    if sha256(base_file) != BASE_SHA256:
        raise ValueError("Base weights do not match the pinned BF16 checkpoint")

    steps = [("sft-r64", 0.5), ("grpo", strength)] if args.variant == "grpo" else [(args.variant, strength)]
    provenance = []
    with ExitStack() as stack:
        base = stack.enter_context(safe_open(base_file, framework="pt", device="cpu"))
        layers = []
        for variant, multiplier in steps:
            repo, revision, checksum, rank, alpha = ADAPTERS[variant]
            local = args.adapters_dir / repo.split("/")[-1] if args.adapters_dir else Path(snapshot_download(
                repo, revision=revision, allow_patterns=["adapter_model.safetensors", "adapter_config.json"]
            ))
            weights = local / "adapter_model.safetensors"
            config = json.loads((local / "adapter_config.json").read_bytes())
            if sha256(weights) != checksum:
                raise ValueError(f"Unexpected weight checksum for {repo}")
            if (config["r"], config["lora_alpha"], config["peft_type"], config["bias"]) != (rank, alpha, "LORA", "none"):
                raise ValueError(f"Unexpected adapter configuration for {repo}")
            if any(config.get(k) for k in (
                "rank_pattern", "alpha_pattern", "fan_in_fan_out", "use_dora", "use_rslora", "use_qalora",
            )):
                raise ValueError(f"Unsupported LoRA settings for {repo}")
            scale = multiplier * alpha / rank
            reader = stack.enter_context(safe_open(weights, framework="pt", device="cpu"))
            layers.append((reader, adapter_tensors(reader), rank, scale))
            provenance.append(dict(repo=repo, revision=revision, sha256=checksum, strength=multiplier, scale=scale))
        with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="qwen-merge-") as temporary:
            candidate = Path(temporary) / "checkpoint"
            candidate.mkdir()
            tensors = merge_tensors(base, layers)
            merged_shard = candidate / base_file.name
            save_file(tensors, str(merged_shard), metadata={"format": "pt"})
            for name in MODEL_FILES:
                shutil.copyfile(base_dir / name, candidate / name)
            merged = sha256(merged_shard)
            expected = REFERENCE_MERGES.get((args.variant, strength))
            match = merged == expected if expected else None
            (candidate / "merge_manifest.json").write_text(json.dumps({
                "base_model": BASE_REPO, "base_revision": BASE_REVISION, "base_sha256": BASE_SHA256,
                "adapters": provenance, "merged_sha256": merged,
                "reference_merge_sha256": expected, "matches_reference": match,
            }, indent=2) + "\n", encoding="utf-8")
            candidate.rename(args.output)
    print(f"Saved {args.output}")
    print(f"Merged shard SHA-256: {merged}")
    if match is not None:
        print(f"Matches archived evaluation shard: {match}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=ADAPTERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strength", type=float, help="Default: 0.5 for SFT and 1.0 for GRPO")
    parser.add_argument("--base-dir", type=Path, help="Path to the original downloaded BF16 checkpoint")
    parser.add_argument("--adapters-dir", type=Path, help="Parent folder containing the local adapter repos")
    args = parser.parse_args()
    strength = args.strength if args.strength is not None else (1.0 if args.variant == "grpo" else 0.5)
    if not 0 < strength <= 1:
        parser.error("--strength must be in (0, 1]")
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error("--output must be a new directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build(args, strength)


if __name__ == "__main__":
    main()
