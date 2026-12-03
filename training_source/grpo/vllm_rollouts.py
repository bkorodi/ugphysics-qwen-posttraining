"""vLLM worker and trainer-side transport for live-policy, four-by-four rollouts."""
import asyncio
from contextlib import aclosing, contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from protocol import CLOSE, GROUP, ROOT, START, STOPS, capture, digest, read


def requests(groups, tokenized, seed):
    return [dict(id=g["id"], presentation=g["presentation"], rollout=i + 1,
                 seed=seed + GROUP * g["presentation"] + i, tokens=tokenized[g["id"]])
            for g in groups for i in range(GROUP)]


def decode_action_rows(pending, returned, tokenizer, cfg):
    """Align sampled log probabilities to the policy action mask by token index."""
    if len(pending) != len(returned):
        raise ValueError("vLLM returned the wrong number of completions")
    result = []
    for request, row in zip(pending, returned, strict=True):
        identity = ("id", "presentation", "rollout", "seed")
        if any(row[key] != request[key] for key in identity):
            raise ValueError("vLLM rollout ordering or identity differs")
        rollout = capture(row["ids"], tokenizer.decode, cfg["training_thinking_tokens"], cfg["training_answer_tokens"])
        if rollout.ids != row["ids"] or len(row["logps"]) != len(rollout.ids):
            raise ValueError("vLLM returned inconsistent token/probability lengths")
        sampled = [value for value, use in zip(row["logps"], rollout.sampled, strict=True) if use]
        if not sampled or any(x is None or not math.isfinite(x) or x > 0.0001 for x in sampled):
            raise ValueError("Missing or invalid sampled-token log probability")
        result.append((rollout, sampled, request["seed"]))
    return result


class LiveVLLM:
    def __init__(self, stdin, reply, process, scratch):
        self.stdin, self.reply, self.process, self.scratch = stdin, reply, process, scratch

    def send(self, record):
        self.stdin.write(json.dumps(record, allow_nan=False) + "\n")
        self.stdin.flush()
        line = self.reply.readline()
        if not line:
            raise RuntimeError("vLLM rollout process exited; see worker.log")
        return json.loads(line)

    def generate(self, model, tokenizer, tokenized, groups, cfg, policy_step, *, probe=False):
        pending = requests(groups, tokenized, cfg["seed"])
        with tempfile.TemporaryDirectory(prefix="policy-", dir=self.scratch) as directory:
            folder = Path(directory)
            model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
            adapter_hash = digest(folder / "adapter_model.safetensors")
            began = time.perf_counter()
            reply = self.send(dict(action="generate", requests=pending, path=str(folder), adapter_sha256=adapter_hash,
                                   thinking=cfg["training_thinking_tokens"], answer=cfg["training_answer_tokens"],
                                   temperature=cfg["temperature"], step=policy_step, probe=probe))
            wall = time.perf_counter() - began
        if reply["step"] != policy_step or reply["adapter_sha256"] != adapter_hash or reply["loaded_targets"] != 186:
            raise ValueError("vLLM failed to confirm the current policy update")
        return decode_action_rows(pending, reply.pop("rows"), tokenizer, cfg), {**reply, "backend_wall_seconds": wall}


@contextmanager
def live_engine(python, model_path, cfg, work):
    if python is None:
        raise ValueError("vLLM backend requires --vllm-python")
    read_fd, write_fd = os.pipe()
    env = dict(os.environ)
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)  # vLLM sleep uses its own CUDA allocator.
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        process = subprocess.Popen([str(python), "-u", str(ROOT / "vllm_rollouts.py"), str(write_fd),
                                    str(model_path), str(work / "config.json")], env=env, pass_fds=[write_fd],
                                   stdin=subprocess.PIPE, text=True, encoding="utf-8")
    except BaseException:
        os.close(read_fd)
        raise
    finally:
        os.close(write_fd)
    with os.fdopen(read_fd, encoding="utf-8") as reply:
        try:
            live = LiveVLLM(process.stdin, reply, process, work)
            ready = live.send(dict(action="ready"))
            if ready["version"] != cfg["evaluation_vllm"] or ready["max_concurrency"] != GROUP * cfg["questions_per_update"]:
                raise ValueError("Unexpected vLLM rollout environment")
            live.environment = ready
            yield live
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


async def one_request(engine, request, adapter, settings):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from ugphysics_runtime import Capture, prompt_think_suffix

    think, answer = settings["thinking"], settings["answer"]
    suffix = prompt_think_suffix(request["tokens"], START, CLOSE)
    params = SamplingParams(temperature=settings["temperature"], top_p=1.0, top_k=-1, min_p=0.0,
                            presence_penalty=0.0, repetition_penalty=1.0, seed=request["seed"],
                            max_tokens=think + answer + 1, thinking_token_budget=think + suffix,
                            stop_token_ids=list(STOPS), logprobs=0, detokenize=False,
                            output_kind=RequestOutputKind.DELTA)
    request_id = f'{adapter.lora_int_id}-{request["presentation"]}-{request["rollout"]}'
    collected = Capture(CLOSE, frozenset(STOPS), think, answer)
    logps = []
    stream = engine.generate({"prompt_token_ids": request["tokens"]}, params, request_id,
                             lora_request=adapter, reasoning_ended=False)
    async with aclosing(stream):
        async for update in stream:
            for output in update.outputs:
                if output.index != 0 or output.logprobs is None or len(output.logprobs) != len(output.token_ids):
                    raise ValueError(f"vLLM did not return aligned token log probabilities: {request_id}")
                before = len(collected.ids)
                collected.accept(output.token_ids)
                accepted = len(collected.ids) - before
                for i in range(accepted):
                    token = output.token_ids[i]
                    forced = collected.thinking_end == "forced" and before + i == think
                    logps.append(None if forced else output.logprobs[i][token].logprob)
            if collected.stop_type or update.finished:
                if not update.finished:
                    await engine.abort(request_id)
                break
    if collected.stop_type is None or len(logps) != len(collected.ids):
        raise RuntimeError(f"vLLM stopped without a recorded EOS or cap: {request_id}")
    return {**{k: request[k] for k in ("id", "presentation", "rollout", "seed")},
            "ids": collected.ids, "logps": logps}


async def policy_probe(engine, adapter, tokens):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0, detokenize=False)
    result = None
    async with aclosing(engine.generate({"prompt_token_ids": tokens}, params,
                                        f"policy-probe-{adapter.lora_int_id}", lora_request=adapter)) as stream:
        async for result in stream:
            pass
    if result is None or len(result.prompt_logprobs or []) != len(tokens):
        raise ValueError("vLLM failed the fixed-input adapter probe")
    return [entry[token].logprob for token, entry in zip(tokens[1:], result.prompt_logprobs[1:], strict=True)]


async def serve(stream, model_path, cfg):
    import torch
    import vllm
    from safetensors import safe_open
    from vllm.config import ReasoningConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.lora.request import LoRARequest
    from vllm.v1.engine.async_llm import AsyncLLM

    if (vllm.__version__, torch.__version__, torch.version.cuda) != (cfg["evaluation_vllm"], "2.13.0+cu130", "13.0"):
        raise ValueError("Unexpected vLLM rollout software stack")
    width = GROUP * cfg["questions_per_update"]
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=model_path, tokenizer=model_path, dtype="bfloat16", language_model_only=True, tensor_parallel_size=1,
        max_model_len=13312, max_num_seqs=width, max_num_batched_tokens=cfg["vllm_max_batched_tokens"],
        gpu_memory_utilization=cfg["vllm_gpu_memory_utilization"], enable_prefix_caching=False,
        generation_config="vllm", reasoning_config=ReasoningConfig(reasoning_parser="qwen3",
                                                                     reasoning_start_str="<think>",
                                                                     reasoning_end_str="</think>"),
        logprobs_mode="processed_logprobs", enable_lora=True, max_loras=1, max_cpu_loras=1,
        max_lora_rank=cfg["lora_rank"], enable_sleep_mode=True, worker_extension_cls="vllm_worker_ext.RolloutWorker",
    ))
    previous_step = None
    adapter_id = 0

    def reply(data):
        print(json.dumps(data, allow_nan=False), file=stream, flush=True)

    try:
        await engine.sleep(level=1)
        while line := await asyncio.to_thread(sys.stdin.readline):
            record = json.loads(line)
            if record["action"] == "ready":
                reply(dict(version=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                           max_concurrency=width))
                continue
            if record["action"] != "generate":
                raise ValueError("Unexpected rollout command")
            step = record["step"]
            if previous_step is not None and step <= previous_step:
                raise ValueError("Refusing a stale or duplicate policy step")
            began = time.perf_counter()
            if not await engine.wake_up():
                raise RuntimeError("vLLM did not wake completely")
            if adapter_id and not await engine.remove_lora(adapter_id):
                raise RuntimeError("Could not evict previous policy adapter")
            adapter_id += 1
            path = Path(record["path"]) / "adapter_model.safetensors"
            if digest(path) != record["adapter_sha256"]:
                raise ValueError("Rollout adapter hash differs from trainer snapshot")
            with safe_open(str(path), framework="pt", device="cpu") as f:
                names = sorted(k for k in f.keys() if k.endswith(".lora_A.weight"))
                if len(names) != 186 or set(f.keys()) != set(names) | {k.replace(".lora_A.", ".lora_B.") for k in names}:
                    raise ValueError("Rollout adapter does not contain exactly the 186 expected A/B pairs")
            adapter = LoRARequest(f"policy-{step}", adapter_id, record["path"])
            if not await engine.add_lora(adapter):
                raise RuntimeError("vLLM declined the current policy adapter")
            coverage = await engine.collective_rpc("verify_policy_adapter", args=(adapter_id, names))
            if len(coverage) != 1 or len(coverage[0]) != 186:
                raise RuntimeError("vLLM did not verify all live LoRA targets")
            ready = time.perf_counter()
            pending = record["requests"]
            if not 0 < len(pending) <= width or len(pending) % GROUP or len({p["seed"] for p in pending}) != len(pending):
                raise ValueError("Invalid independent rollout request batch")
            tasks = []
            async with asyncio.TaskGroup() as group:
                for request in pending:
                    tasks.append(group.create_task(one_request(engine, request, adapter, record)))
            generation_seconds = time.perf_counter() - ready
            probe = await policy_probe(engine, adapter, pending[0]["tokens"][:64]) if record["probe"] else None
            used_mib = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                                    "--format=csv,noheader,nounits"], text=True).strip())
            await engine.sleep(level=1)
            previous_step = step
            reply(dict(step=step, adapter_sha256=record["adapter_sha256"], loaded_targets=len(coverage[0]),
                       concurrency=len(pending), sync_seconds=ready - began, generation_seconds=generation_seconds,
                       device_used_mib_before_sleep=used_mib,
                       generation_and_sync_seconds=time.perf_counter() - began, probe=probe,
                       rows=[task.result() for task in tasks]))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    with os.fdopen(int(sys.argv[1]), "w", encoding="utf-8") as output:
        asyncio.run(serve(output, sys.argv[2], read(Path(sys.argv[3]))))
