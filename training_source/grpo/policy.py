"""Single-device rollout generation and sampled-token GRPO loss."""
import math

from protocol import CLOSE, GROUP, STOPS, capture


class PhaseControl:
    """One batched stream per question, with independent per-sequence budgets."""
    def __init__(self, torch, device, think, answer, temperature, trace):
        self.torch = torch
        self.think_cap, self.answer_cap = think, answer
        self.temperature, self.trace = temperature, trace
        self.ended = torch.zeros(GROUP, dtype=torch.bool, device=device)
        self.closed = torch.zeros_like(self.ended)
        self.thinking = torch.zeros(GROUP, dtype=torch.long, device=device)
        self.answers = torch.zeros_like(self.thinking)
        self.logps = []

    def logits(self, input_ids, scores):
        self.forced = ~self.ended & ~self.closed & (self.thinking == self.think_cap)
        normalized = scores / self.temperature
        if self.trace:
            self.previous = normalized
        limited = normalized.masked_fill(self.forced[:, None], float("-inf"))
        limited[:, CLOSE] = self.torch.where(self.forced, 0.0, limited[:, CLOSE])
        return limited

    def stop(self, input_ids, scores):
        picked = input_ids[:, -1]
        if self.trace:
            observed = self.previous.gather(1, picked[:, None]).squeeze(1) - self.previous.logsumexp(-1)
            self.logps.append(observed)
        eos = (picked == STOPS[0]) | (picked == STOPS[1])
        active = ~self.ended & ~eos
        self.answers += (active & self.closed).long()
        self.thinking += (active & ~self.closed & (picked != CLOSE)).long()
        self.closed |= active & (picked == CLOSE)
        self.ended |= eos | (self.answers == self.answer_cap)
        return self.ended.clone()


def sample_group(model, tokenizer, prompt, seed, cfg, *, trace=False):
    import torch
    from transformers import GenerationConfig, LogitsProcessorList, StoppingCriteriaList

    device = next(model.parameters()).device
    think, answer = cfg["training_thinking_tokens"], cfg["training_answer_tokens"]
    phases = PhaseControl(torch, device, think, answer, cfg["temperature"], trace)
    options = GenerationConfig(do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                               repetition_penalty=1.0, max_new_tokens=think + answer + 1,
                               eos_token_id=list(STOPS), pad_token_id=STOPS[0], use_cache=True,
                               bos_token_id=tokenizer.bos_token_id, renormalize_logits=False,
                               return_dict_in_generate=False, disable_compile=True)
    inputs = torch.tensor([prompt], device=device).repeat(GROUP, 1)
    model.eval()
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        with torch.no_grad():
            sequences = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                       generation_config=options, logits_processor=LogitsProcessorList([phases.logits]),
                                       stopping_criteria=StoppingCriteriaList([phases.stop]),
                                       logits_to_keep=1)
    observed = torch.stack(phases.logps, dim=1).cpu() if trace else None
    if trace:
        del phases.previous

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    rollouts = [capture(ids, decode, think, answer) for ids in sequences[:, len(prompt):].tolist()]
    return rollouts, observed


def sampled_logps(base, prompt, rollout, chunk, temperature):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    device = next(base.parameters()).device
    inputs = torch.tensor([prompt + rollout.ids], device=device)
    # Target position i is predicted from the preceding token. The forced close
    # stays in the input context but is excluded before projecting any logits.
    locations = torch.tensor(rollout.sampled, dtype=torch.bool, device=device)
    hidden = base.model(input_ids=inputs, use_cache=False).last_hidden_state
    states = hidden[0, len(prompt) - 1:-1][locations]
    targets = inputs[0, len(prompt):][locations]

    def selected(state, target):
        logits = base.lm_head(state).float() / temperature
        return -F.cross_entropy(logits, target, reduction="none")

    parts = zip(states.split(chunk), targets.split(chunk), strict=True)
    return torch.cat([checkpoint(selected, state, target, use_reentrant=False, preserve_rng_state=False)
                      if hidden.requires_grad else selected(state, target) for state, target in parts])


def loss_terms(current, reference, advantage, beta, correction=1.0):
    # Each rollout gets one on-policy update. The likelihood ratio is one at
    # scoring time; detaching its denominator retains the correct gradient.
    ratio = (current - current.detach()).exp()
    if beta:
        delta = reference - current
        kl = delta.expm1() - delta
        return (-advantage * ratio * correction + beta * kl).mean(), kl.detach().mean()
    return (-advantage * ratio * correction).mean(), current.detach().new_zeros(())


def backward_rollout(model, base, prompt, rollout, advantage, cfg, normalization, *, behavior=None, diagnostics=None):
    import torch

    if not any(rollout.sampled):
        raise ValueError("No policy action in generation")
    if advantage == 0 and not cfg["kl_beta"] and behavior is None:
        return 0.0
    reference = None
    if cfg["kl_beta"]:
        with model.disable_adapter(), torch.no_grad():
            reference = sampled_logps(base, prompt, rollout, cfg["logprob_chunk_tokens"], cfg["temperature"])
    # Dropout is zero. Training mode activates non-reentrant checkpointing.
    model.train()
    current = sampled_logps(base, prompt, rollout, cfg["logprob_chunk_tokens"], cfg["temperature"])
    correction = 1.0
    if behavior is not None:
        observed = current.new_tensor(behavior)
        if observed.shape != current.shape:
            raise ValueError("Behavior logprobs do not match sampled policy actions")
        delta = current.detach() - observed
        limit = math.log(cfg["vllm_importance_ratio_cap"])
        correction = delta.clamp(max=limit).exp()
        diagnostics.append(dict(tokens=delta.numel(), abs_sum=float(delta.abs().sum()),
                                abs_max=float(delta.abs().max()), clipped=int((delta > limit).sum())))
    loss, kl = loss_terms(current, reference, advantage, cfg["kl_beta"], correction)
    normalized = loss / normalization
    if not torch.isfinite(normalized):
        raise FloatingPointError("Non-finite GRPO objective")
    normalized.backward()
    return float(kl)


def backward_group(model, base, prompt, rollouts, group_advantages, cfg, groups_in_update, *,
                   behavior=None, diagnostics=None):
    if behavior is None:
        behavior = [None] * GROUP
    return sum(backward_rollout(model, base, prompt, rollout, advantage, cfg, GROUP * groups_in_update,
                                behavior=logps, diagnostics=diagnostics)
               for rollout, advantage, logps in zip(rollouts, group_advantages, behavior, strict=True)) / GROUP


def check_trace(base, prompt, rollouts, observed, cfg):
    import torch

    deltas = []
    with torch.no_grad():
        for i, rollout in enumerate(rollouts):
            expected = sampled_logps(base, prompt, rollout, cfg["logprob_chunk_tokens"], cfg["temperature"]).cpu()
            cached = observed[i, :len(rollout.ids)][rollout.sampled]
            if len(expected) != len(cached) or not torch.isfinite(expected).all() or not torch.isfinite(cached).all():
                raise ValueError("Cached rollout and policy scoring actions differ")
            deltas.extend((expected - cached).abs().tolist())
    maximum = max(deltas)
    if not math.isfinite(maximum) or maximum > cfg["sampling_logprob_tolerance"]:
        raise RuntimeError(f"Cached rollout vs teacher-forced max logprob delta: {maximum:.4g}")
    return dict(sampled_actions=len(deltas), max_logprob_delta=maximum, mean_logprob_delta=sum(deltas) / len(deltas))
