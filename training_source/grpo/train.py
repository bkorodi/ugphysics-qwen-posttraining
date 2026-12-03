"""Train a new LoRA policy on the verified half-strength rank-64 BF16 merge."""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time

from policy import backward_group, backward_rollout, check_trace, sample_group
from protocol import (ADAPTER_HASH, BASE_HASH, BASELINE, CLOSE, GROUP, MODEL, ORIGINAL_CHECKPOINT, REVISION, ROOT, START,
                      STOPS, capture, config, consistent, digest, read, reward_client, score_group, summarize,
                      token_digest, train_plan, write)


def prepare_model(work, reference, continuation=None):
    from arc_eval import adapter_identity, model_file, verify_merge_math
    from merge_checkpoint import merge
    from ugphysics_runtime import resolve_base

    source = work / "sft_checkpoint"
    identity = adapter_identity(source, "r64_on")
    previous = read(work / "inputs" / "baseline_merge.json")
    expected = dict(model=MODEL, base_revision=REVISION, base_sha256=BASE_HASH, adapter_sha256=ADAPTER_HASH,
                    adapter_strength=0.5, effective_lora_scale=1.0, quantization=None, updated_tensors=186)
    if any(previous[key] != value for key, value in expected.items()):
        raise ValueError("Prior evaluation did not use the requested SFT model")
    base = resolve_base().resolve()
    if digest(model_file(base)) != BASE_HASH:
        raise ValueError("Pinned base shard fails its checksum")
    local = work / "sft_merged"
    candidates = (local, Path("/workspace") / BASELINE / "merged",
                  Path("/workspace/grpo-physics-epoch1/sft_merged"),
                  Path("/workspace/grpo-physics-vllm-fast/sft_merged"))
    if continuation:
        candidates = (Path(continuation["frozen_base_path"]).parent, *candidates)
    selected = next((candidate for candidate in candidates
                     if (candidate / "merge_manifest.json").is_file() and (candidate / "model").is_dir()), None)
    if selected is None:
        local.mkdir(exist_ok=True)
        merge(base, source, local / "model", {"base_revision": REVISION}, expected_base_sha256=BASE_HASH,
              quantization=None, adapter_strength=0.5)
        selected = local
    detail = read(selected / "merge_manifest.json")
    if any(detail[key] != value for key, value in expected.items()) or detail["changed_tensors"] <= 0:
        raise ValueError("Half-strength merge provenance does not match")
    merged = (selected / "model").resolve()
    checks = verify_merge_math(base, source, merged, identity["effective_lora_scale"])
    for name in ("config.json", "tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        if digest(base / name) != digest(merged / name):
            raise ValueError(f"Merged model changed {name}")
    result = dict(base_model=MODEL, base_revision=REVISION, base_path=str(base), base_sha256=BASE_HASH,
                  starting_policy_path=str(merged), pre_grpo_baseline_path=str(merged),
                  starting_policy_sha256=digest(model_file(merged)), sft_checkpoint_path=str(source.resolve()),
                  source_checkpoint_project_path=ORIGINAL_CHECKPOINT, merge=detail, checked_merge_tensors=checks,
                  adapter_identity=identity)
    if continuation and result["starting_policy_sha256"] != continuation["frozen_base_sha256"]:
        raise ValueError("Continuation does not use the parent epoch's frozen SFT base")
    consistent(reference, result)
    return merged


def load_policy(merged, cfg, restore=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import GenerationConfig, Qwen3_5ForConditionalGeneration

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        merged, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    base.requires_grad_(False)
    base.generation_config = GenerationConfig()
    targets = [name for name, module in base.named_modules()
               if "language_model" in name.split(".") and isinstance(module, torch.nn.Linear)]
    if len(targets) != 186 or any(p.dtype != torch.bfloat16 for p in base.parameters() if p.is_floating_point()):
        raise ValueError("Unexpected text projections or base precision")
    if restore is None:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", target_modules=targets, r=cfg["lora_rank"],
                                               lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, bias="none"))
    else:
        model = PeftModel.from_pretrained(base, restore / "adapter", is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if "fast_kernels" in cfg:
        from fast_kernel_test import configure_training_kernels
        bindings = configure_training_kernels(base, cfg["fast_kernels"])
        print(f"Trainer kernel bindings: {json.dumps(bindings)}", flush=True)
    return base, model


def encode(prompts, tokenizer, cfg):
    markers = [tokenizer.encode(text, add_special_tokens=False) for text in ("<think>", "</think>")]
    if markers != [[START], [CLOSE]]:
        raise ValueError("Unexpected Qwen boundary tokens")
    result = {}
    for row in prompts:
        messages = [{"role": "user", "content": row["prompt"]}]
        if set(row) != {"id", "prompt"} or row["id"] in result:
            raise ValueError("Prompt batch contains keys or duplicate IDs")
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=True)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        limit = 13312
        if (not text.endswith("<think>\n") or START not in tokens
                or len(tokens) + cfg["training_thinking_tokens"] + cfg["training_answer_tokens"] + 1 > limit):
            raise ValueError(f"Prompt does not fit configured training context: {row['id']}")
        result[row["id"]] = tokens
    return result


def collect_group(model, tokenizer, prompt, group, cfg, reward, *, trace=False):
    started = time.perf_counter()
    completions, observed = sample_group(model, tokenizer, prompt, group["seed"], cfg, trace=trace)
    gen_time = time.perf_counter() - started
    advantages, row = grade_group(group, completions, cfg, reward)
    return completions, advantages, {**row, "generation_seconds": gen_time}, observed


def grade_group(group, completions, cfg, reward):
    grades, advantages = score_group(group["id"], completions, reward, cfg["advantage_epsilon"])
    rollouts = [dict(rollout=i, advantage=a, **g, token_ids=r.ids, action_mask=r.sampled,
                     generated_tokens=len(r.ids), thinking_tokens=r.thinking_tokens, answer_tokens=r.answer_tokens,
                     close=r.close, stop_reason=r.stop_reason, visible_response=r.visible)
                for i, (r, g, a) in enumerate(zip(completions, grades, advantages, strict=True), 1)]
    return advantages, dict(**group, rollouts=rollouts)


def vllm_update(engine, base, model, tokenizer, tokenized, groups, reward, cfg, policy_step, *, smoke_probe=False):
    import torch

    torch.cuda.empty_cache()
    print(f"vLLM policy {policy_step}: submitting {len(groups) * GROUP} rollouts", flush=True)
    results, meta = engine.generate(model, tokenizer, tokenized, groups, cfg, policy_step, probe=smoke_probe)
    print(f"vLLM policy {policy_step}: generation done in {meta['generation_seconds']:.1f}s, "
          "scoring and backpropagating", flush=True)
    rows, divergences, diagnostics = [], [], []
    for i, group in enumerate(groups):
        samples, behavior, seeds = zip(*results[i * GROUP:(i + 1) * GROUP], strict=True)
        adv, row = grade_group(group, samples, cfg, reward)
        for rollout, seed, logps in zip(row["rollouts"], seeds, behavior, strict=True):
            rollout.update(seed=seed, behavior_logprobs=logps)
        if smoke_probe and not any(adv):
            adv = [-1.0, 1.0, -1.0, 1.0]
        prompt = tokenized[group["id"]]
        divergences.append(backward_group(model, base, prompt, samples, adv, cfg, len(groups),
                                          behavior=behavior, diagnostics=diagnostics))
        rows.append(row)
    count = sum(r["tokens"] for r in diagnostics)
    meta.update(mean_abs_logprob_delta=sum(r["abs_sum"] for r in diagnostics) / count,
                max_abs_logprob_delta=max(r["abs_max"] for r in diagnostics),
                importance_clipped_fraction=sum(r["clipped"] for r in diagnostics) / count)
    if not meta["mean_abs_logprob_delta"] <= cfg["vllm_smoke_mean_logprob_delta"]:
        raise ValueError(f"vLLM and trainer logprobs disagree: {meta['mean_abs_logprob_delta']:.4f}")
    return rows, divergences, meta


def checkpoint(work, output, model, optimizer, scheduler, step, cursor, manifest_hash):
    import torch

    path = output / "checkpoints" / f"checkpoint-{step:04d}"
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="checkpoint-", dir=work) as temp:
        stage = Path(temp) / "state"
        model.save_pretrained(stage / "adapter", safe_serialization=True)
        torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()), stage / "optimizer.pt")
        files = {str(p.relative_to(stage)): digest(p) for p in stage.rglob("*") if p.is_file()}
        write(stage / "complete.json", dict(step=step, cursor=cursor, manifest_sha256=manifest_hash,
                                            learning_rate=optimizer.param_groups[0]["lr"], files=files))
        stage.rename(path)
    print(f"saved {path} after {cursor} question presentations", flush=True)


def latest(output):
    checkpoints = sorted((output / "checkpoints").glob("checkpoint-*"),
                         key=lambda p: int(p.name.rsplit("-", 1)[1]))
    if not checkpoints:
        return None
    path = checkpoints[-1]
    info = read(path / "complete.json")
    for name, checksum in info["files"].items():
        if digest(path / name) != checksum:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    return path


def verify_parent_adapter(model, checkpoint):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(str(checkpoint / "adapter" / "adapter_model.safetensors"), device="cpu")
    loaded = get_peft_model_state_dict(model)
    if saved.keys() != loaded.keys() or any(not torch.equal(value, loaded[key].detach().cpu())
                                           for key, value in saved.items()):
        raise ValueError("Restored LoRA weights differ from the final parent adapter")


def restart_parent_optimizer(optimizer, checkpoint, cfg, continuation):
    import torch

    saved = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(saved["optimizer"])
    parent_steps = continuation["parent_policy_steps"]
    if saved["scheduler"]["last_epoch"] != parent_steps:
        raise ValueError("Parent optimizer and scheduler do not match the final step")
    for group in optimizer.param_groups:
        if group["lr"] != continuation["parent_terminal_lr"] or group["initial_lr"] != continuation["parent_peak_lr"]:
            raise ValueError("Parent optimizer schedule does not match the requested restart")
        for param in group["params"]:
            slot = optimizer.state[param]
            if (slot["exp_avg"].shape != param.shape or slot["exp_avg_sq"].shape != param.shape
                    or not 0 < float(slot["step"]) <= parent_steps):
                raise ValueError("Parent AdamW moment shapes or update counters differ")
        # Keep moments and counters. The completed epoch's scheduler would
        # otherwise leave the optimizer at a zero learning rate.
        group["lr"] = group["initial_lr"] = cfg["learning_rate"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "export"))
    parser.add_argument("--reward-python", type=Path, required=True)
    parser.add_argument("--vllm-python", type=Path)
    args = parser.parse_args()
    import torch
    from transformers import AutoTokenizer

    work, output = Path.cwd(), Path.cwd() / "outputs"
    cfg = config(work / "config.json")
    use_vllm = cfg.get("rollout_backend") == "vllm"
    device = torch.device("cuda:0")
    if (torch.cuda.device_count() != 1 or "RTX 5090" not in torch.cuda.get_device_name(device)
            or torch.cuda.get_device_capability(device) != (12, 0) or "sm_120" not in torch.cuda.get_arch_list()
            or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("RTX 5090 with native BF16 and sm_120 support is required")
    if torch.__version__ != cfg["training_torch"] or version("transformers") != cfg["training_transformers"]:
        raise RuntimeError("Training environment differs from the pinned configuration")
    output.mkdir(exist_ok=True)
    restored = latest(output)
    if args.action == "export":
        if not (output / "training_summary.json").is_file() or restored is None:
            raise ValueError("Cannot export until training completes")
        from export_ugphysics import export
        export(work, restored)
        return
    prepared = read(work / "inputs" / "data_manifest.json")
    parent_checkpoint, continuation = None, None
    if "continuation" in cfg:
        from continuation import verify_parent
        parent = work / "continuation"
        parent_checkpoint = parent / cfg["continuation"]["checkpoint"]
        continuation = verify_parent(parent, parent_checkpoint, cfg, prepared)
    merged = prepare_model(work, output / "model_identity.json", continuation)
    for name in ("prompts.json", "reward_keys_500.jsonl", "reward_checker.py", "reward_keys_manifest.json"):
        if digest(work / "inputs" / name) != prepared["files"][name]:
            raise ValueError(f"Staged data failed verification: {name}")
    for name, checksum in prepared["tokenizer_files"].items():
        if digest(merged / name) != checksum:
            raise ValueError(f"Released tokenizer differs from preflight: {name}")
    prompts = read(work / "inputs" / "prompts.json")
    tokenizer = AutoTokenizer.from_pretrained(merged, local_files_only=True, trust_remote_code=False)
    tokenized = encode(prompts, tokenizer, cfg)
    if list(tokenized) != prepared["ordered_ids"] or len(tokenized) != 500:
        raise ValueError("Frozen prompt set differs")
    if {qid: token_digest(ids) for qid, ids in tokenized.items()} != prepared["prompt_token_sha256"]:
        raise ValueError("Tokenizer did not reproduce all locally verified prompts")
    plan = train_plan(tokenized, cfg)
    consistent(output / "train_plan.json", plan)
    manifest = dict(config=cfg, model=read(output / "model_identity.json"), data=prepared,
                    optimizer="fused AdamW", scheduler="linear warmup then cosine to zero", lora_dropout=0.0,
                    gradient_checkpointing="non-reentrant", base_precision="bfloat16", cpu_activation_offload=False,
                    generation="four categorical draws per question, shared group seed, no filtering",
                    policy_objective="on-policy per-completion mean GRPO with sampled KL to starting policy",
                    forced_tokens="forced close is in context and excluded from loss",
                    planned_updates=len(plan), planned_rollouts=500 * cfg["epochs"] * cfg["samples_per_question"],
                    packages={k: version(k) for k in ("torch", "transformers", "peft", "accelerate", "safetensors")},
                    source_sha256={p.name: digest(p) for p in ROOT.glob("*.py")},
                    gpu=torch.cuda.get_device_name(device),
                    allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    if use_vllm:
        manifest.update(generation="vLLM BF16, one live adapter per update, independent per-rollout seeds, no filtering",
                        policy_objective="sampled-token truncated importance correction and KL to starting policy",
                        rollout_concurrency=GROUP * cfg["questions_per_update"])
    if "fast_kernels" in cfg:
        manifest["packages"].update({name: version(name) for name in
                                     ("fla-core", "causal-conv1d", "triton")})
    if continuation:
        manifest["continuation"] = continuation
    manifest_path = output / "manifest.json"
    consistent(manifest_path, manifest)
    mh = digest(manifest_path)
    state = read(restored / "complete.json") if restored else None
    start = state["step"] if state else 0
    cursor = sum(map(len, plan[:start]))
    if state and (state["manifest_sha256"] != mh or state["cursor"] != cursor or not 1 <= start <= len(plan)):
        raise ValueError("Checkpoint does not match the data cursor and manifest")
    if args.action == "train" and start == len(plan):
        finalize(output, plan)
        return

    torch.manual_seed(cfg["seed"])
    resume_checkpoint = restored if args.action == "train" else None
    base, model = load_policy(merged, cfg, resume_checkpoint or parent_checkpoint)
    if parent_checkpoint and not resume_checkpoint:
        verify_parent_adapter(model, parent_checkpoint)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], fused=True)
    if parent_checkpoint and not resume_checkpoint:
        restart_parent_optimizer(optimizer, parent_checkpoint, cfg, continuation)

    def schedule(step):
        warm = min(cfg["warmup_updates"], len(plan) - 1)
        if warm and step < warm:
            return (step + 1) / warm
        return (1 + math.cos(math.pi * (step - warm) / (len(plan) - warm))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    if parent_checkpoint and not resume_checkpoint:
        print(f"Loaded parent adapter and AdamW moments at step {continuation['parent_policy_steps']}; "
              f"restarted warmup at LR {scheduler.get_last_lr()[0]:.8g}", flush=True)
    if state and args.action == "train":
        saved = torch.load(restored / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if (optimizer.param_groups[0]["lr"] != state["learning_rate"]
                or scheduler.get_last_lr()[0] != state["learning_rate"] or scheduler.last_epoch != start):
            raise ValueError("Resumed learning rate and scheduler step differ from saved checkpoint")
        print(f"resumed step {start}, question cursor {cursor}, LR {state['learning_rate']:.8g}", flush=True)

    with ExitStack() as stack:
        reward = stack.enter_context(reward_client(args.reward_python, work / "inputs" / "reward_keys_500.jsonl"))
        engine = None
        if use_vllm:
            from vllm_rollouts import live_engine
            engine = stack.enter_context(live_engine(args.vllm_python, merged, cfg, work))
            consistent(output / "rollout_environment.json", engine.environment)
        if args.action == "smoke":
            if use_vllm:
                vllm_smoke(output, engine, base, model, tokenizer, tokenized, plan, reward, cfg, params, mh, optimizer)
            else:
                smoke(output, base, model, tokenizer, tokenized, plan, reward, cfg, params, mh)
            return
        for step, groups in enumerate(plan[start:], start + 1):
            torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            details = {}
            if use_vllm:
                offset = continuation["parent_policy_steps"] if continuation else 0
                rows, divergences, details = vllm_update(engine, base, model, tokenizer, tokenized,
                                                        groups, reward, cfg, offset + step - 1)
                generation_seconds = details["generation_seconds"]
            else:
                rows, divergences = [], []
                for group in groups:
                    prompt = tokenized[group["id"]]
                    samples, adv, row, _ = collect_group(model, tokenizer, prompt, group, cfg, reward)
                    divergences.append(backward_group(model, base, prompt, samples, adv, cfg, len(groups)))
                    rows.append(row)
                generation_seconds = sum(r["generation_seconds"] for r in rows)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True))
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            elapsed = time.perf_counter() - began
            cursor += len(groups)
            all_tokens = sum(r["generated_tokens"] for row in rows for r in row["rollouts"])
            stats = dict(step=step, cursor=cursor, lr=lr, next_lr=optimizer.param_groups[0]["lr"], seconds=elapsed,
                         generation_tokens_per_second=all_tokens / generation_seconds,
                         training_rollout_tokens_per_second=all_tokens / elapsed, mean_sampled_kl=statistics.mean(divergences),
                         grad_norm=grad_norm, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                         peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, **summarize(rows))
            if use_vllm:
                stats["vllm"] = details
            if continuation:
                stats.update(global_step=continuation["parent_policy_steps"] + step,
                             global_cursor=continuation["parent_presentations"] + cursor)
            write(output / "steps" / f"{step:04d}.json", dict(metrics=stats, groups=rows))
            print(json.dumps(stats, allow_nan=False), flush=True)
            if step % cfg["checkpoint_every_updates"] == 0 or step == len(plan):
                checkpoint(work, output, model, optimizer, scheduler, step, cursor, mh)
    finalize(output, plan)


def vllm_smoke(output, engine, base, model, tokenizer, tokenized, plan, reward, cfg, params, manifest_hash, optimizer):
    import torch

    groups = plan[0]
    if len(groups) != cfg["questions_per_update"]:
        raise ValueError("Smoke update has fewer questions than configured")
    kernel_test = None
    if "fast_kernels" in cfg:
        from fast_kernel_test import benchmark
        print("Comparing optimized CUDA training kernels with the Torch fallback", flush=True)
        kernel_test = benchmark(base, model, tokenized, groups, cfg)
        write(output / "kernel_benchmark.json", kernel_test)
        print(json.dumps(kernel_test), flush=True)
        if not kernel_test["passed"]:
            raise RuntimeError("Optimized CUDA kernel logprob/gradient comparison failed")
    quick = {**cfg, "training_thinking_tokens": 2, "training_answer_tokens": 4}
    shortened, _ = engine.generate(model, tokenizer, tokenized, groups[:1], quick, 0)
    if not any(r.close == "forced" and r.sampled.count(False) == 1 for r, _, _ in shortened):
        raise ValueError("vLLM smoke did not exercise and mask a forced close")
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    probes = []
    for index in (1, 2):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        rows, _, meta = vllm_update(engine, base, model, tokenizer, tokenized, groups, reward, cfg, index,
                                    smoke_probe=True)
        grad = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True))
        if grad <= 0:
            raise ValueError("vLLM smoke did not exercise a nonzero policy update")
        optimizer.step()
        probes.append(meta.pop("probe"))
        elapsed = time.perf_counter() - start
        total_tokens = sum(r["generated_tokens"] for row in rows for r in row["rollouts"])
        rounds.append(dict(**meta, **summarize(rows), grad_norm=grad, seconds=elapsed,
                           generation_tokens_per_second=total_tokens / meta["generation_seconds"],
                           end_to_end_tokens_per_second=total_tokens / elapsed))
    if rounds[0]["adapter_sha256"] == rounds[1]["adapter_sha256"] or any(not v for v in probes):
        raise ValueError("The second vLLM batch did not receive a different policy snapshot")
    deltas = [abs(a - b) for a, b in zip(*probes, strict=True)]
    if not deltas or max(deltas) <= 1e-6 or not all(map(math.isfinite, deltas)):
        raise ValueError("Applying the updated adapter did not change vLLM's fixed-input log probabilities")
    write(output / "smoke.json", dict(manifest_sha256=manifest_hash, backend="vllm", consecutive_updates=rounds,
                                      fixed_prompt_max_logprob_change=max(deltas),
                                      fast_kernel_benchmark=kernel_test,
                                      peak_trainer_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                                      peak_trainer_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
    print("vLLM smoke passed: two updates, live adapter refresh verified. Smoke updates are discarded.", flush=True)


def smoke(output, base, model, tokenizer, tokenized, plan, reward, cfg, params, manifest_hash):
    import torch

    quick = {**cfg, "training_thinking_tokens": 2, "training_answer_tokens": 4}
    group = plan[0][0]
    prompt = tokenized[group["id"]]
    shortened, _, _, trace = collect_group(model, tokenizer, prompt, group, quick, reward, trace=True)
    if not any(r.close == "forced" and r.sampled.count(False) == 1 for r in shortened):
        raise ValueError("Smoke did not exercise a forced close")
    parity = check_trace(base, prompt, shortened, trace, quick)
    # Use a long prompt at the actual caps to measure generation and backprop footprint.
    group = max((p for update in plan for p in update), key=lambda p: len(tokenized[p["id"]]))
    prompt = tokenized[group["id"]]
    torch.cuda.reset_peak_memory_stats()
    samples, adv, row, _ = collect_group(model, tokenizer, prompt, group, cfg, reward)
    # Exercise the policy gradient even when the four real binary rewards tie.
    test_adv = adv if any(adv) else [-1.0, 1.0, -1.0, 1.0]
    kl = backward_group(model, base, prompt, samples, test_adv, cfg, 1)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"], error_if_nonfinite=True))
    if grad_norm <= 0:
        raise ValueError("Smoke did not produce a policy gradient")
    stats = summarize([row])
    sampled_peak = dict(peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    model.zero_grad(set_to_none=True)
    # A real rollout may end early. Exercise teacher-forced scoring and
    # backward at both caps even when the sampled group never reaches them.
    token = tokenizer.encode(" physics", add_special_tokens=False)[0]
    if token in (CLOSE, START, *STOPS):
        raise ValueError("Unexpected special token in the full-length diagnostic")
    think, answer = cfg["training_thinking_tokens"], cfg["training_answer_tokens"]
    maximum = capture([token] * think + [CLOSE] + [token] * answer, tokenizer.decode, think, answer)
    if maximum.sampled.count(False) != 1 or maximum.sampled[think] or maximum.stop_reason != "answer_cap":
        raise ValueError("Full-length diagnostic did not mask the injected close")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    backward_rollout(model, base, prompt, maximum, 1.0, cfg, 1)
    max_length_check = dict(sequence_tokens=len(prompt) + len(maximum.ids), sampled_tokens=sum(maximum.sampled),
                            grad_norm=float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"],
                                                                         error_if_nonfinite=True)),
                            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    if max_length_check["grad_norm"] <= 0:
        raise ValueError("Full-length diagnostic did not produce a policy gradient")
    write(output / "smoke.json", dict(manifest_sha256=manifest_hash, parity=parity, smoke_group=row,
                                      initial_sampled_kl=kl, grad_norm=grad_norm, **stats,
                                      synthetic_advantage_for_gradient_check=not any(adv),
                                      **sampled_peak, max_length_check=max_length_check))
    print("GPU smoke passed; no smoke updates were applied", flush=True)


def finalize(output, plan):
    rows = [read(output / "steps" / f"{i:04d}.json") for i in range(1, len(plan) + 1)]
    groups = []
    for saved, scheduled in zip(rows, plan, strict=True):
        if [{key: row[key] for key in p} for p, row in zip(scheduled, saved["groups"], strict=True)] != scheduled:
            raise ValueError("Saved rollout ledger does not match scheduled presentations")
        for group in saved["groups"]:
            if [r["rollout"] for r in group["rollouts"]] != [1, 2, 3, 4]:
                raise ValueError("Missing or duplicate training rollout")
        groups.extend(saved["groups"])
    stats = summarize(groups)
    write(output / "training_summary.json", dict(**stats, updates=len(plan),
                                                final_checkpoint=latest(output).name,
                                                update_seconds=sum(r["metrics"]["seconds"] for r in rows)))


if __name__ == "__main__":
    main()
