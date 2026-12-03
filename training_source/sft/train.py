"""Train Qwen3.5-2B LoRA adapters with resumable optimizer checkpoints."""
import argparse
import gzip
import json
import math
import os
import random
import statistics
import time
import traceback
from importlib.metadata import version
from pathlib import Path

from prepare import BASE_REPO, sha256

BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
SEED = 42
ACCUMULATION = 2
LR = 1e-4


def read_split(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def length_stats(rows):
    lengths = sorted(row["tokens"] for row in rows)
    return dict(min=lengths[0], median=statistics.median(lengths), max=lengths[-1],
                mean=statistics.mean(lengths), tokens=sum(lengths))


def select(rows, mode):
    ordered = sorted(rows, key=lambda row: (row["tokens"], row["id"]))
    if mode == "stress":
        selected = list(reversed(ordered[-4:]))
        if len(selected) != 4 or selected[-1]["tokens"] < 0.95 * 8192:
            raise ValueError("Stress test needs four near-cap examples")
        return selected
    if len(ordered) < 100:
        raise ValueError("Timing pilot needs at least 100 distinct examples")
    selected = [ordered[((2 * i + 1) * len(ordered)) // 200] for i in range(100)]
    random.Random(SEED).shuffle(selected)
    return selected


def update_plan(rows, mode, epochs):
    """Shuffle each full-training epoch independently and keep its short final batch."""
    orders = []
    for epoch in range(epochs):
        order = list(range(len(rows)))
        if mode == "full":
            random.Random(SEED + epoch).shuffle(order)
        orders.append(order)
    return [order[start:start + ACCUMULATION]
            for order in orders for start in range(0, len(order), ACCUMULATION)]


def encode_rows(rows, tokenizer):
    tokenized = []
    for row in rows:
        text = row["text"]
        prefix = text[:row["prompt_chars"]]
        ids = tokenizer.encode(text, add_special_tokens=False)
        prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
        if (len(ids) != row["tokens"] or len(prompt_ids) != row["prompt_tokens"]
                or ids[:len(prompt_ids)] != prompt_ids or ids[-1] != tokenizer.eos_token_id
                or not text[len(prefix):].partition("</think>")[2].strip()):
            raise ValueError(f"Tokenizer or assistant mask mismatch at {row['id']}")
        tokenized.append((ids, len(prompt_ids)))
    return tokenized


def chunked_loss(backbone, head, input_ids, labels, chunk_size):
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    hidden = backbone(input_ids=input_ids, use_cache=False).last_hidden_state
    shifted_labels = labels[:, 1:]
    supervised = shifted_labels != -100
    states = hidden[:, :-1, :][supervised]
    targets = shifted_labels[supervised]

    def cross_entropy(state, target):
        return F.cross_entropy(head(state).float(), target, reduction="sum")

    # Recompute projection and CE on backward so all vocabulary logits never coexist.
    pairs = zip(states.split(chunk_size), targets.split(chunk_size))
    if hidden.requires_grad:
        return sum(checkpoint(cross_entropy, state, target, use_reentrant=False,
                              preserve_rng_state=False) for state, target in pairs)
    return sum(cross_entropy(state, target) for state, target in pairs)


def write_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_base(model_path, base_precision="nf4"):
    import torch
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    options = {}
    if base_precision == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    return Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa", **options,
    )


def text_linear_targets(base, linear_type):
    return [name for name, module in base.named_modules()
            if "language_model" in name.split(".") and isinstance(module, linear_type)]


def main(args):
    import bitsandbytes as bnb
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import (
        AutoTokenizer, get_cosine_schedule_with_warmup, set_seed,
    )

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Expose one CUDA GPU with native BF16 support")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    if ("RTX 5090" not in properties.name or torch.cuda.get_device_capability(device) != (12, 0)
            or "sm_120" not in torch.cuda.get_arch_list()):
        raise RuntimeError("Expected a single RTX 5090 and a PyTorch build with sm_120")
    gpu = dict(name=properties.name, capability=[properties.major, properties.minor],
               total_gib=properties.total_memory / 2**30, cuda=torch.version.cuda,
               pytorch_architectures=torch.cuda.get_arch_list())
    print(json.dumps({"gpu": gpu}), flush=True)
    meta_path = args.dataset / "manifest.json"
    data = json.loads(meta_path.read_bytes())
    if data["base_repo"] != BASE_REPO or data["max_length"] != 8192:
        raise ValueError("This pilot uses the released Qwen3.5-2B and the 8,192-token corpus")
    for name in ("train.jsonl.gz", "validation.jsonl.gz"):
        if sha256(args.dataset / name) != data["files"][name]:
            raise ValueError(f"Dataset checksum mismatch for {name}")
    train = read_split(args.dataset / "train.jsonl.gz")
    valid = read_split(args.dataset / "validation.jsonl.gz")
    held_out = set(data["validation_ids"])
    if held_out.intersection(row["id"] for row in train):
        raise ValueError("Training contains a held-out validation ID")
    if {row["id"] for row in valid} != set(data["retained_validation_ids"]):
        raise ValueError("Validation IDs differ from the manifest")
    selected = train if args.mode == "full" else select(train, args.mode)
    epochs = args.epochs if args.mode == "full" else 1
    plan = update_plan(selected, args.mode, epochs)
    updates = len(plan)
    epoch_updates = math.ceil(len(selected) / ACCUMULATION)
    if args.stop_after is not None and not 0 < args.stop_after < updates:
        raise ValueError("--stop-after must be an intermediate optimizer step")

    if args.model_path:
        model_path = args.model_path.resolve()
        if (model_path / "adapter_config.json").exists():
            raise ValueError("--model-path must contain released weights, with no adapter")
    else:
        model_path = Path(snapshot_download(
            BASE_REPO, revision=args.revision, token=False,
            allow_patterns=["*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json",
                            "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"],
        ))
    for name, manifest_key in (("tokenizer.json", "tokenizer_sha256"), ("chat_template.jinja", "chat_template_sha256")):
        if sha256(model_path / name) != data[manifest_key]:
            raise ValueError(f"{name} differs from the dataset tokenizer; select the matching released revision")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    # Verify the local encoder's boundary and token counts across the full retained corpus.
    train_ids = encode_rows(train, tokenizer)
    eval_ids = encode_rows(valid, tokenizer)
    by_id = {row["id"]: encoded for row, encoded in zip(train, train_ids)}
    batches = [by_id[row["id"]] for row in selected]
    print(f"Verified all {len(train) + len(valid)} retained examples with the released tokenizer.", flush=True)

    manifest = dict(base_repo=BASE_REPO, baseline_repo=BASE_REPO, base_snapshot=str(model_path),
                    base_revision=args.revision, dataset_sha256=sha256(meta_path), gpu=gpu, mode=args.mode, loss=args.loss,
                    chunk_size=args.chunk_size if args.loss == "chunked" else None,
                    packages={name: version(name) for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes")},
                    seed=SEED, microbatch=1, accumulation=ACCUMULATION, lr=LR, warmup=0 if args.mode == "stress" else 5,
                    scheduler="cosine", optimizer="AdamW8bit", weight_decay=0.0, max_grad_norm=1.0,
                    quantization="nf4-double" if args.base_precision == "nf4" else "none",
                    compute_dtype="bf16", attention="sdpa", lora_r=args.lora_rank,
                    lora_alpha=args.lora_alpha, lora_dropout=0.05, gradient_checkpointing="non_reentrant",
                    cpu_activation_offload=False, max_length=8192, updates=updates, epochs=epochs,
                    sample=[dict(id=row["id"], tokens=row["tokens"]) for row in selected],
                    sample_lengths=length_stats(selected), corpus_lengths=length_stats(train))
    if args.base_precision == "bf16":
        manifest.update(base_precision="bf16", cuda_allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    if args.mode == "full":
        manifest.update(hourly_usd=args.hourly_usd, cuda_allocator=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                        min_input_tokens_per_second=args.min_tokens_per_second, validation_every_steps=250)
    out = args.output.resolve()
    manifest_path = out / "run_manifest.json"
    if args.resume:
        if json.loads(manifest_path.read_bytes()) != manifest:
            raise ValueError("Run settings changed since checkpoint creation")
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise FileExistsError(f"Run directory is already in use: {out}")
        write_json(manifest_path, manifest)

    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    phase = "model load"
    try:
        base = load_base(model_path, args.base_precision)
        base.requires_grad_(False)
        base.config.use_cache = base.config.text_config.use_cache = False
        quantized = bool(getattr(base, "is_loaded_in_4bit", False))
        if args.base_precision == "nf4":
            targets = text_linear_targets(base, bnb.nn.Linear4bit)
            if not quantized:
                raise RuntimeError("Expected an NF4 base model")
        else:
            if (quantized or getattr(base, "is_quantized", False)
                    or any(p.dtype != torch.bfloat16 or p.device != device
                           for p in base.parameters() if p.is_floating_point())):
                raise RuntimeError("Expected unquantized BF16 base weights on the GPU")
            targets = text_linear_targets(base, torch.nn.Linear)
        if not targets:
            raise RuntimeError("No eligible text linear projections found")
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", target_modules=targets,
                                               r=args.lora_rank, lora_alpha=args.lora_alpha,
                                               lora_dropout=0.05, bias="none"))
        model.peft_config["default"].base_model_name_or_path = BASE_REPO
        model.peft_config["default"].revision = args.revision
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        parameters = [param for param in model.parameters() if param.requires_grad]
        model.print_trainable_parameters()
        print(json.dumps(dict(base_precision=args.base_precision, text_projections=len(targets),
                              lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                              adapter_dtypes=sorted({str(p.dtype) for p in parameters}))), flush=True)
        optimizer = bnb.optim.AdamW8bit(parameters, lr=LR, weight_decay=0.0)
        scheduler = get_cosine_schedule_with_warmup(optimizer, manifest["warmup"], updates)
        records, elapsed, base_eval = [], 0.0, None
        validations = []

        def memory():
            return dict(peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)

        def objective(batch, loss_mode=args.loss):
            ids, prefix = batch
            input_ids = torch.tensor([ids], device=device)
            labels = input_ids.clone()
            labels[:, :prefix] = -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if loss_mode == "stock":
                    return model(input_ids=input_ids, labels=labels, use_cache=False).loss * (len(ids) - prefix)
                return chunked_loss(base.model, base.lm_head, input_ids, labels, args.chunk_size)

        def evaluate():
            started = time.perf_counter()
            model.eval()
            tokens = sum(len(ids) - prefix for ids, prefix in eval_ids)
            with torch.no_grad():
                total = sum(float(objective(batch)) for batch in eval_ids)
            if not math.isfinite(total):
                raise RuntimeError("Non-finite validation loss")
            return dict(loss=total / tokens, examples=len(eval_ids), supervised_tokens=tokens,
                        seconds=time.perf_counter() - started)

        def save(step, checkpoint_report=None):
            phase_path = out / f"checkpoint-{step}.partial"
            final_path = out / f"checkpoint-{step}"
            if phase_path.exists():
                import shutil
                shutil.rmtree(phase_path)
            phase_path.mkdir()
            model.save_pretrained(phase_path, safe_serialization=True)
            torch.save(dict(step=step, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(device),
                            records=records, elapsed=elapsed, base_eval=base_eval, validations=validations),
                       phase_path / "training_state.pt")
            if checkpoint_report is not None:
                write_json(phase_path / "metrics.json", checkpoint_report)
            files = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p))
                     for p in phase_path.iterdir() if p.is_file()}
            write_json(phase_path / "files.json", files)
            phase_path.rename(final_path)

        probe_param = next(param for name, param in model.named_parameters() if ".lora_B." in name)
        if args.mode == "stress" and args.loss == "chunked":
            phase = "short stock versus chunked loss and gradient check"
            batch = by_id[min(train, key=lambda row: row["tokens"])["id"]]
            token_count = len(batch[0]) - batch[1]
            model.eval()
            stock = objective(batch, "stock") / token_count
            stock.backward()
            gradient = probe_param.grad.detach().clone()
            optimizer.zero_grad(set_to_none=True)
            chunked = objective(batch, "chunked") / token_count
            chunked.backward()
            stock_grad = gradient.float().flatten()
            chunked_grad = probe_param.grad.detach().float().flatten()
            stock_norm = torch.linalg.vector_norm(stock_grad).item()
            if not math.isfinite(stock_norm) or stock_norm == 0:
                raise RuntimeError("Stock loss produced an invalid reference adapter gradient")
            relative_l2 = torch.linalg.vector_norm(chunked_grad - stock_grad).item() / stock_norm
            cosine = torch.nn.functional.cosine_similarity(stock_grad, chunked_grad, dim=0).item()
            print(json.dumps({"loss_check": {"stock": stock.detach().item(), "chunked": chunked.detach().item(),
                                             "gradient_relative_l2": relative_l2, "gradient_cosine": cosine}}),
                  flush=True)
            torch.testing.assert_close(chunked, stock, rtol=2e-3, atol=1e-4)
            # BF16 projection shapes can produce different rounding, especially near zero.
            # Check the gradient's direction and magnitude across the complete tensor.
            if not relative_l2 <= 0.10 or not cosine >= 0.995:
                raise RuntimeError("Chunked loss gradient differs materially from the stock gradient")
            optimizer.zero_grad(set_to_none=True)
            print("Stock and chunked short-example loss and gradient check passed.", flush=True)
            del stock, chunked, gradient, stock_grad, chunked_grad

        if args.resume:
            phase = "checkpoint restore"
            checkpoint = args.resume.resolve()
            if checkpoint.parent != out:
                raise ValueError("Resume checkpoint must be inside the run directory")
            set_peft_model_state_dict(model, load_file(checkpoint / "adapter_model.safetensors"))
            state = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=True)
            records, elapsed, base_eval = state["records"], state["elapsed"], state["base_eval"]
            if (state["step"] != len(records) or state["step"] != state["scheduler"]["last_epoch"]
                    or checkpoint.name != f"checkpoint-{len(records)}"):
                raise ValueError("Checkpoint optimizer step differs from the recorded sample cursor")
            validations = state.get("validations", [])
            if records[-1]["examples_seen"] != sum(map(len, plan[:state["step"]])):
                raise ValueError("Restored example cursor differs from the training plan")
            expected_lr = LR * scheduler.lr_lambdas[0](state["step"])
            if not math.isclose(state["optimizer"]["param_groups"][0]["lr"], expected_lr, rel_tol=1e-12):
                raise ValueError("Restored optimizer LR differs from the cosine schedule")
            if args.mode == "full":
                saved_metrics = json.loads((checkpoint / "metrics.json").read_bytes())
                if (saved_metrics != validations[-1]
                        or saved_metrics["examples_seen"] != records[-1]["examples_seen"]
                        or not math.isclose(saved_metrics["next_lr"], expected_lr, rel_tol=1e-12)):
                    raise ValueError("Restored LR or cursor differs from the checkpoint metrics")
            optimizer.load_state_dict(state["optimizer"])
            if optimizer.state[probe_param]["step"] != len(records):
                raise ValueError("Restored AdamW step differs from the sample cursor")
            scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"], device)
            del state
            resume_report = dict(resumed_checkpoint=str(checkpoint), optimizer_steps_restored=len(records),
                                 examples_already_seen=records[-1]["examples_seen"],
                                 next_lr=optimizer.param_groups[0]["lr"])
            write_json(out / "resume.json", resume_report)
            print(json.dumps(resume_report), flush=True)
        elif args.mode != "stress":
            phase = "released baseline validation forward"
            with model.disable_adapter():
                base_eval = evaluate()
            print(json.dumps({"released_baseline_validation": base_eval}), flush=True)

        model.train()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        limit = args.stop_after or updates
        if args.stop_after is not None and limit <= len(records):
            raise ValueError("--stop-after must follow the restored optimizer step")
        first_step = len(records) + 1
        examples_seen = records[-1]["examples_seen"] if records else 0
        for step in range(first_step, limit + 1):
            start = time.perf_counter()
            indexes = plan[step - 1]
            group = [batches[index] for index in indexes]
            count = sum(len(ids) - prefix for ids, prefix in group)
            optimizer.zero_grad(set_to_none=True)
            lr = optimizer.param_groups[0]["lr"]
            loss_total = 0.0
            for index, batch in zip(indexes, group):
                example_id = selected[index]["id"]
                phase = f"forward ({args.loss}), update {step}, {example_id}, {len(batch[0])} tokens"
                loss = objective(batch) / count
                loss_total += float(loss.detach())
                phase = f"backward ({args.loss}), update {step}, {example_id}, {len(batch[0])} tokens"
                loss.backward()
                del loss
            phase = f"gradient clipping, update {step}"
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
            if not math.isfinite(loss_total) or norm <= 0:
                raise RuntimeError("Non-finite loss or zero adapter gradient")
            phase = f"optimizer, update {step}"
            verify_update = args.mode == "stress" or (args.resume and step == first_step)
            previous = probe_param.detach().clone() if verify_update else None
            optimizer.step()
            if optimizer.state[probe_param]["step"] != step:
                raise RuntimeError(f"AdamW state failed to advance to step {step}")
            if previous is not None and lr and torch.equal(probe_param, previous):
                raise RuntimeError(f"Adapter parameter did not update at step {step}")
            scheduler.step()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            elapsed += seconds
            examples_seen += len(group)
            row = dict(step=step, examples_seen=examples_seen, input_tokens=sum(len(ids) for ids, _ in group),
                       seconds=seconds, loss=loss_total, grad_norm=norm, lr=lr, **memory())
            records.append(row)
            print(json.dumps(row), flush=True)
            if args.mode == "full" and args.min_tokens_per_second and step >= 200 and step % 50 == 0:
                recent = records[-150:]
                rate = sum(r["input_tokens"] for r in recent) / sum(r["seconds"] for r in recent)
                if rate < args.min_tokens_per_second:
                    raise RuntimeError(f"Throughput dropped to {rate:.0f} input tokens/sec at step {step}")
            check_every = {"pilot": 25, "stress": updates, "full": 250}[args.mode]
            if step % check_every == 0 or step % epoch_updates == 0 or step == limit:
                checkpoint_report = None
                if args.mode == "full":
                    phase = f"checkpoint validation, update {step}"
                    optimizer.zero_grad(set_to_none=True)
                    validation = evaluate()
                    model.train()
                    previous_step = validations[-1]["step"] if validations else 0
                    interval = records[previous_step:]
                    speed = sum(r["input_tokens"] for r in interval) / sum(r["seconds"] for r in interval)
                    checkpoint_report = dict(step=step, examples_seen=examples_seen, training_loss=loss_total,
                                             validation=validation, input_tokens_per_second=speed,
                                             next_lr=optimizer.param_groups[0]["lr"], **memory())
                    validations.append(checkpoint_report)
                phase = f"checkpoint save, update {step}"
                save(step, checkpoint_report)
                if checkpoint_report is not None:
                    print(json.dumps({"checkpoint": checkpoint_report}), flush=True)

        results = dict(complete=len(records) == updates, steps=len(records), examples=examples_seen,
                       update_seconds=elapsed, records=records, base_validation=base_eval)
        if args.mode == "full":
            results["validations"] = validations
            if len(records) == updates:
                results["full_validation"] = validations[-1]["validation"]
        elif len(records) == updates and args.mode == "pilot":
            phase = "trained adapter validation forward"
            results["pilot_validation"] = evaluate()
        write_json(out / ("results.json" if len(records) == updates else f"results-step-{limit}.json"), results)
    except torch.OutOfMemoryError:
        print(json.dumps(dict(cuda_oom=True, phase=phase,
                              peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                              peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)), flush=True)
        traceback.print_exc()
        return 42
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stress", "pilot", "full"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--epochs", type=int, default=2, help="Epochs in full mode")
    parser.add_argument("--base-precision", choices=("nf4", "bf16"), default="nf4")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, help="Defaults to twice the LoRA rank")
    parser.add_argument("--loss", choices=("stock", "chunked"), default="stock")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--hourly-usd", type=float, help="Billed Vast.ai running rate for a full run")
    parser.add_argument("--min-tokens-per-second", type=float, default=0.0)
    options = parser.parse_args()
    if options.mode == "full" and (options.hourly_usd is None or not math.isfinite(options.hourly_usd)
                                   or options.hourly_usd <= 0):
        parser.error("Full mode requires the billed --hourly-usd rate")
    if not math.isfinite(options.min_tokens_per_second) or options.min_tokens_per_second < 0:
        parser.error("--min-tokens-per-second must be finite and nonnegative")
    if options.lora_alpha is None:
        options.lora_alpha = 2 * options.lora_rank
    if min(options.chunk_size, options.epochs, options.lora_rank, options.lora_alpha) < 1:
        parser.error("--chunk-size, --epochs, --lora-rank and --lora-alpha must be positive")
    raise SystemExit(main(options))
