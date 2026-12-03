"""Verify and stage a completed GRPO run as the parent of a new epoch."""
import argparse
from pathlib import Path
import shutil

from protocol import GROUP, ROOT, config, digest, read


def verify_parent(source, checkpoint, cfg, data=None):
    link = cfg["continuation"]
    manifest_path = source / "manifest.json"
    manifest_hash = digest(manifest_path)
    if manifest_hash != link["parent_manifest_sha256"]:
        raise ValueError("Parent GRPO manifest SHA-256 does not match the continuation config")
    manifest = read(manifest_path)
    schedule_options = {"continuation", "learning_rate", "warmup_updates"}
    expected = {key: value for key, value in cfg.items() if key not in schedule_options}
    original = {key: value for key, value in manifest["config"].items() if key not in schedule_options}
    if original != expected or manifest["config"]["epochs"] != link["epoch_offset"]:
        raise ValueError("Parent GRPO settings do not match this continued epoch")
    if data is not None and manifest["data"] != data:
        raise ValueError("The frozen training prompts or reward keys changed")
    summary = read(source / "training_summary.json")
    state = read(checkpoint / "complete.json")
    if (checkpoint.name != link["checkpoint"] or summary["final_checkpoint"] != checkpoint.name
            or state["manifest_sha256"] != manifest_hash or state["step"] != manifest["planned_updates"]
            or state["step"] != summary["updates"] or state["cursor"] != summary["groups"]
            or state["cursor"] * GROUP != summary["rollouts"] or summary["rollouts"] != manifest["planned_rollouts"]
            or state["cursor"] != len(manifest["data"]["ordered_ids"]) * link["epoch_offset"]
            or state["learning_rate"] != 0.0):
        raise ValueError("Parent is not the final completed GRPO epoch")
    required = {"optimizer.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"}
    if not required <= state["files"].keys():
        raise ValueError("Parent checkpoint is missing the adapter or optimizer")
    for name, checksum in state["files"].items():
        path = (checkpoint / name).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or digest(path) != checksum:
            raise ValueError(f"Parent checkpoint checksum mismatch: {name}")
    return dict(parent_run=link["run"], parent_checkpoint=checkpoint.name,
                parent_manifest_sha256=manifest_hash, parent_checkpoint_sha256=digest(checkpoint / "complete.json"),
                parent_adapter_sha256=state["files"]["adapter/adapter_model.safetensors"],
                parent_optimizer_sha256=state["files"]["optimizer.pt"],
                parent_policy_steps=state["step"], parent_presentations=state["cursor"],
                parent_terminal_lr=state["learning_rate"], parent_peak_lr=manifest["config"]["learning_rate"],
                optimizer_moments="continued", scheduler="new warmup and cosine cycle",
                kl_reference="unchanged frozen half-strength SFT model",
                frozen_base_sha256=manifest["model"]["starting_policy_sha256"],
                frozen_base_path=manifest["model"]["starting_policy_path"])


def local_parent(cfg, data=None):
    link = cfg["continuation"]
    source = ROOT / "vast_runs" / link["run"] / "outputs"
    checkpoint = source / "checkpoints" / link["checkpoint"]
    return source, checkpoint, verify_parent(source, checkpoint, cfg, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    cfg = config(args.config)
    if "continuation" not in cfg:
        return
    source, checkpoint, info = local_parent(cfg)
    args.stage.mkdir()
    for name in ("manifest.json", "training_summary.json"):
        shutil.copyfile(source / name, args.stage / name)
    shutil.copytree(checkpoint, args.stage / checkpoint.name)
    verify_parent(args.stage, args.stage / checkpoint.name, cfg)
    print(f"Staged {info['parent_run']}/{checkpoint.name} with verified adapter and optimizer checksums.", flush=True)


if __name__ == "__main__":
    main()
