"""Frozen GRPO inputs, reward transport, and rollout accounting."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess

ROOT = Path(__file__).resolve().parent
CLOSE, START, STOPS = 248069, 248068, (248044, 248046)
GROUP = 4
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
MODEL = "Qwen/Qwen3.5-2B"
BASE_HASH = "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1"
ADAPTER_HASH = "2a2fcfe4a50592d672a91bc5e91f2d33da31597f735fbd5346fafbab453ac98d"
ORIGINAL_CHECKPOINT = "work/qlora-2b-reasoning/vast_runs/physics-full-bf16-r64/outputs/full/checkpoint-2383"
BASELINE = "ugphysics-vllm-r64-half-500-a4k"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def consistent(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Resume provenance differs: {path}")
    if not path.exists():
        write(path, value)


def config(path):
    cfg = read(path)
    if cfg["samples_per_question"] != GROUP:
        raise ValueError("Exactly four independent draws per question are required")
    for key in ("epochs", "questions_per_update", "training_thinking_tokens", "training_answer_tokens",
                "lora_rank", "lora_alpha", "logprob_chunk_tokens", "checkpoint_every_updates"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Expected a positive integer: {key}")
    for key in ("weight_decay", "kl_beta", "sampling_logprob_tolerance"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Expected a nonnegative finite value: {key}")
    for key in ("temperature", "learning_rate", "advantage_epsilon", "max_grad_norm"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Expected a positive finite value: {key}")
    if type(cfg["warmup_updates"]) is not int or cfg["warmup_updates"] < 0:
        raise ValueError("Expected nonnegative integer warmup_updates")
    backend = cfg.get("rollout_backend", "transformers")
    if backend not in {"transformers", "vllm"}:
        raise ValueError(f"Unexpected rollout backend: {backend}")
    if backend == "vllm" and (
            not 0 < cfg["vllm_gpu_memory_utilization"] < 1
            or type(cfg["vllm_max_batched_tokens"]) is not int or cfg["vllm_max_batched_tokens"] < 1
            or not 1 <= cfg["vllm_importance_ratio_cap"] < float("inf")
            or not 0 < cfg["vllm_smoke_mean_logprob_delta"] < float("inf")):
        raise ValueError("Invalid vLLM rollout or correction settings")
    if "fast_kernels" in cfg:
        kernels = cfg["fast_kernels"]
        if (backend != "vllm" or cfg["training_torch"] != "2.13.0+cu130"
                or type(kernels.get("use_causal_conv1d", True)) is not bool
                or (kernels["flash_linear_attention"], kernels["causal_conv1d"], kernels["triton"])
                != ("0.6.0", "1.7.0", "3.7.1")
                or type(kernels["benchmark_tokens"]) is not int
                or not 3 <= kernels["benchmark_tokens"] <= cfg["training_answer_tokens"]
                or not 0 < kernels["max_mean_logprob_delta"] < float("inf")
                or not 0 < kernels["min_gradient_cosine"] <= 1):
            raise ValueError("Invalid or incompatible fast-kernel settings")
    if "continuation" in cfg:
        link = cfg["continuation"]
        if (backend != "vllm" or not re.fullmatch(r"grpo-physics-[A-Za-z0-9-]+", link["run"])
                or not re.fullmatch(r"checkpoint-[0-9]+", link["checkpoint"])
                or not re.fullmatch(r"[a-f0-9]{64}", link["parent_manifest_sha256"])
                or type(link["epoch_offset"]) is not int or link["epoch_offset"] < 1):
            raise ValueError("Invalid GRPO continuation identity")
    return cfg


def train_plan(ids, cfg):
    offset = cfg.get("continuation", {}).get("epoch_offset", 0)
    batches, position = [], offset * len(ids)
    for epoch in range(offset, offset + cfg["epochs"]):
        order = list(ids)
        random.Random(cfg["seed"] + epoch).shuffle(order)
        groups = []
        for qid in order:
            groups.append(dict(id=qid, epoch=epoch + 1, presentation=position, seed=cfg["seed"] + position))
            position += 1
        size = cfg["questions_per_update"]
        batches.extend(groups[begin:begin + size] for begin in range(0, len(groups), size))
    return batches


def render_dataset(checker, renderer):
    """Pass a projection containing only question text and schema to the original renderer."""
    result = []
    for qid, row in checker.rows.items():
        schema = {}
        for key, field in row["fields"].items():
            item = {name: field[name] for name in ("type", "unit", "hint") if name in field}
            if item["type"] == "choice":
                item["hint"] = "short category label"
            if item["type"] in {"vector", "axis"}:
                item["values"] = [None] * len(field["values"])
            schema[key] = item
        prompt = renderer({"id": qid, "question": row["question"], "fields": schema})
        prefix = row["question"] + "\n\n"
        if not prompt.startswith(prefix):
            raise ValueError(f"Frozen question changed: {qid}")
        template = json.loads(re.search(r"(?m)^Final answer: (.+)$", prompt[len(prefix):])[1])

        def placeholders(value):
            if isinstance(value, list):
                return bool(value) and all(map(placeholders, value))
            return isinstance(value, str) and re.fullmatch(r"<[^<>]+>( [^<>]+)?", value) is not None

        if list(template) != list(schema) or not all(map(placeholders, template.values())):
            raise ValueError(f"Prompt has unexpected final JSON instructions: {qid}")
        result.append(dict(id=qid, prompt=prompt))
    return result


@dataclass(frozen=True)
class Rollout:
    ids: list
    sampled: list
    close: str | None
    thinking_tokens: int
    answer_tokens: int
    stop_reason: str
    visible: str


def capture(ids, decode, think, answer, *, close_id=CLOSE, stop_ids=STOPS):
    """Replay the batched stopping rules and distinguish forced tokens from actions."""
    thinking, answered, close, reason, first_answer = 0, 0, None, None, 0
    sampled = []
    for i, token in enumerate(ids):
        forced = close is None and thinking == think
        sampled.append(not forced)
        if forced:
            if token != close_id:
                raise ValueError("Expected the injected thinking-close token")
            close, first_answer = "forced", i + 1
        elif token in stop_ids:
            reason = "eos"
            break
        elif close is None:
            if token == close_id:
                close, first_answer = "natural", i + 1
            else:
                thinking += 1
        else:
            answered += 1
            if answered == answer:
                reason = "answer_cap"
                break
    if reason is None:
        raise ValueError("Sequence ended without EOS or an answer cap")
    return Rollout(list(ids[:len(sampled)]), sampled, close, thinking, answered, reason,
                   decode(ids[first_answer:first_answer + answered]) if close else "")


def advantages(rewards, epsilon):
    if len(rewards) != GROUP or any(value not in (0, 1) for value in rewards):
        raise ValueError("Need exactly four binary rewards for the same question")
    mean = sum(rewards) / GROUP
    std = math.sqrt(sum((x - mean) ** 2 for x in rewards) / (GROUP - 1))
    return [(x - mean) / (std + epsilon) for x in rewards]


def score_group(qid, rollouts, reward, epsilon):
    if len(rollouts) != GROUP:
        raise ValueError("A reward group must contain exactly four completions")
    completions = ["</think>" + r.visible if r.close is not None else "" for r in rollouts]
    grades = reward(qid, completions)
    if len(grades) != GROUP:
        raise ValueError("Checker returned the wrong number of grades")
    return grades, advantages([g["reward"] for g in grades], epsilon)


@contextmanager
def reward_client(python, keys):
    worker = subprocess.Popen([str(python), "-u", str(ROOT / "reward_worker.py"), str(keys)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")

    def score(qid, completions):
        worker.stdin.write(json.dumps(dict(id=qid, completions=completions), ensure_ascii=False) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError("Reward worker closed before returning a group")
        result = json.loads(line)
        if result["id"] != qid:
            raise RuntimeError("Reward worker returned a different question ID")
        return result["grades"]

    try:
        yield score
    finally:
        worker.stdin.close()
        try:
            worker.wait(timeout=20)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
        worker.stdout.close()


def summarize(groups):
    reasons = Counter(g["reason"] for group in groups for g in group["rollouts"])
    totals = Counter(sum(r["reward"] for r in group["rollouts"]) for group in groups)
    rows = [r for group in groups for r in group["rollouts"]]
    return dict(groups=len(groups), rollouts=len(rows),
                reward_rate=sum(r["reward"] for r in rows) / len(rows),
                mixed_reward_groups=sum(totals[k] for k in (1, 2, 3)),
                all_zero=totals[0], all_one=totals[4], invalid_json=reasons["missing_or_invalid_final_json"],
                wrong_keys=reasons["wrong_fields"], thinking_cap_hits=sum(r["close"] == "forced" for r in rows),
                answer_cap_hits=sum(r["stop_reason"] == "answer_cap" for r in rows),
                missing_thinking_close=sum(r["close"] is None for r in rows),
                mean_thinking_tokens=sum(r["thinking_tokens"] for r in rows) / len(rows),
                mean_answer_tokens=sum(r["answer_tokens"] for r in rows) / len(rows),
                mean_generated_tokens=sum(r["generated_tokens"] for r in rows) / len(rows))
