"""Rebuild the thinking corpus from the frozen answer-only corpus and saved API records."""
import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

BASE_REPO = "Qwen/Qwen3.5-2B"
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data"
NO_MISSING = re.compile(
    r"^MISSING INFORMATION:[ \t]*(?:none(?: essential)?|nothing|no missing information)(?:[.!;]|$)", re.I
)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_accepted(root, source_manifest):
    digest = hashlib.sha256()
    seen_ids, seen_responses = set(), set()
    items = []
    for name in source_manifest["sources"]:
        source = root / name
        paired = source.with_name("problem_solutions.jsonl") if source.name == "sft_examples.jsonl" else source
        pairs = {item["id"]: item for item in read_rows(paired)}
        for item in read_rows(source):
            example_id = item["id"]
            pair = pairs[example_id]
            question, solution = pair["question"], pair["worked_solution"]
            messages = [{"role": "user", "content": question}, {"role": "assistant", "content": solution}]
            tier = item.get("difficulty_tier", item.get("tier"))
            if item.get("messages", messages) != messages or pair["topic"] != item["topic"]:
                raise ValueError(f"{example_id}: accepted pair differs from the SFT export")
            response_id = pair["solver_response_id"]
            if example_id in seen_ids or not response_id or response_id in seen_responses:
                raise ValueError(f"{example_id}: duplicate example or missing/duplicate response ID")
            seen_ids.add(example_id)
            seen_responses.add(response_id)
            original = dict(id=example_id, messages=messages, topic=item["topic"], difficulty_tier=tier)
            digest.update((json.dumps(original, ensure_ascii=False) + "\n").encode())
            items.append((original, pair, name, paired.relative_to(root).as_posix()))
    if len(items) != source_manifest["rows"] or digest.hexdigest() != source_manifest["sha256"]:
        raise ValueError("The answer-only corpus differs from the frozen source manifest")
    if not set(source_manifest["validation_ids"]) <= seen_ids:
        raise ValueError("A frozen validation ID is missing")
    return items, seen_responses


def find_responses(root, wanted, request_ids):
    """Index raw solve records by API response ID, checking all matching copies."""
    matches = {}

    def add(blob, path):
        record = json.loads(blob)
        response_id = record.get("response_id")
        if response_id not in wanted:
            return
        fields = ("id", "slot_id", "finish_reason", "content", "reasoning_content", "prompt")
        signature = tuple(record.get(field) for field in fields)
        if response_id in matches:
            if matches[response_id][0] != signature:
                raise ValueError(f"Conflicting copies of {response_id} at {path}")
        else:
            matches[response_id] = (signature, path)

    for directory in ("deepseek_physics", "work"):
        for path in sorted((root / directory).glob("**/requests/*.json")):
            if path.stem in request_ids:
                add(path.read_bytes(), path.relative_to(root).as_posix())
    archives = sorted(root.glob("DeepSeek*.zip")) + sorted((root / "work").glob("physics*/**/*.zip"))
    for path in archives:
        with ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                member = Path(name)
                if "requests" in member.parts and member.suffix == ".json" and member.stem in request_ids:
                    add(archive.read(name), f"{path.relative_to(root).as_posix()}::{name}")
    if missing := wanted - matches.keys():
        raise ValueError(f"Missing {len(missing)} raw responses, including {sorted(missing)[:10]}")
    return matches


def render(items, matches, tokenizer_path):
    from jinja2 import Environment

    def raise_exception(message):
        raise ValueError(message)

    template = Environment(
        trim_blocks=True, lstrip_blocks=True,
    ).from_string(tokenizer_path.read_text(encoding="utf-8"))
    for original, pair, source, paired in items:
        example_id = original["id"]
        response_id = pair["solver_response_id"]
        (request_id, slot, finish, content, reasoning, raw_prompt), raw_path = matches[response_id]
        question, solution = (message["content"] for message in original["messages"])
        if request_id != pair["solver_request_id"] or slot != example_id or finish != "stop":
            raise ValueError(f"{example_id}: raw request ID, slot, or finish mismatch")
        if question.strip() not in raw_prompt:
            raise ValueError(f"{example_id}: accepted question differs from the raw prompt")
        if not reasoning or not reasoning.strip():
            raise ValueError(f"{example_id}: missing reasoning")
        answer_match = "exact_after_trim"
        if solution.strip() != content.strip():
            first, _, rest = content.strip().partition("\n")
            if not (NO_MISSING.match(first) and rest.strip() == solution.strip()
                    and (pair.get("solution_recovery") or pair.get("solver_false_missing_heading_stripped"))):
                raise ValueError(f"{example_id}: raw content differs from the accepted solution")
            answer_match = "documented_false_missing_heading_removed"
        for part in (question, reasoning, solution):
            if any(marker in part for marker in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")):
                raise ValueError(f"{example_id}: reserved chat delimiter inside data")
        settings = dict(enable_thinking=True, raise_exception=raise_exception)
        user = dict(role="user", content=question.strip())
        assistant = dict(role="assistant", content=solution.strip(), reasoning_content=reasoning.strip())
        prompt = template.render(messages=[user], add_generation_prompt=True, **settings)
        text = template.render(messages=[user, assistant], add_generation_prompt=False, **settings).rstrip("\n")
        if (not prompt.endswith("<|im_start|>assistant\n<think>\n")
                or text != prompt + reasoning.strip() + "\n</think>\n\n" + solution.strip() + "<|im_end|>"):
            raise ValueError(f"{example_id}: unexpected Qwen thinking template rendering")
        provenance = dict(id=example_id, sft_source=source, accepted_source=paired, raw_source=raw_path,
                          solver_response_id=response_id, solver_request_id=request_id, answer_match=answer_match)
        yield original, provenance, prompt, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Directory with Qwen's tokenizer and template")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--offline-bpe", action="store_true", help="Use the local Qwen BPE reader")
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("--max-length must be positive")
    tokenizer_json = args.tokenizer / "tokenizer.json"
    template_path = args.tokenizer / "chat_template.jinja"
    if args.offline_bpe:
        from offline_bpe import QwenBPE
        encode = QwenBPE(tokenizer_json).encode
    else:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_json))
        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False).ids
    source_path = args.root / "work/qlora-2b-corpus/source_manifest.json"
    source_manifest = json.loads(source_path.read_bytes())
    items, wanted = load_accepted(args.root, source_manifest)
    matches = find_responses(args.root, wanted, {pair["solver_request_id"] for _, pair, _, _ in items})
    held_out = set(source_manifest["validation_ids"])
    args.output.mkdir(parents=True, exist_ok=True)
    counts, verified = Counter(), Counter()
    exclusions, retained_validation = [], []
    files = ("train.jsonl.gz", "validation.jsonl.gz", "joins.jsonl.gz")
    paths = [args.output / name for name in files]
    temp_paths = [path.with_suffix(".tmp") for path in paths]
    with (gzip.open(temp_paths[0], "wt", encoding="utf-8", newline="\n") as train,
          gzip.open(temp_paths[1], "wt", encoding="utf-8", newline="\n") as validation,
          gzip.open(temp_paths[2], "wt", encoding="utf-8", newline="\n") as joins):
        for original, provenance, prompt, text in render(items, matches, template_path):
            example_id = original["id"]
            prefix_ids, ids = encode(prompt), encode(text)
            if ids[:len(prefix_ids)] != prefix_ids or ids[-1] != 248046 or len(ids) <= len(prefix_ids):
                raise ValueError(f"{example_id}: invalid assistant token boundary")
            split = "validation" if example_id in held_out else "train"
            verified[provenance["answer_match"]] += 1
            provenance.update(split=split, tokens=len(ids), prompt_tokens=len(prefix_ids))
            joins.write(json.dumps(provenance) + "\n")
            if len(ids) > args.max_length:
                exclusions.append(dict(id=example_id, split=split, tokens=len(ids)))
                continue
            row = dict(id=example_id, topic=original["topic"], difficulty_tier=original["difficulty_tier"],
                       prompt_chars=len(prompt), prompt_tokens=len(prefix_ids), tokens=len(ids), text=text)
            (validation if split == "validation" else train).write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split] += 1
            if split == "validation":
                retained_validation.append(example_id)
    for temp, path in zip(temp_paths, paths):
        temp.replace(path)
    manifest = dict(base_repo=BASE_REPO, baseline_repo=BASE_REPO, teacher_pairs=len(items),
                    source_manifest_sha256=sha256(source_path), source_corpus_sha256=source_manifest["sha256"],
                    tokenizer_sha256=sha256(tokenizer_json), chat_template_sha256=sha256(template_path),
                    encoder="offline_qwen_bpe" if args.offline_bpe else "huggingface_tokenizers",
                    max_length=args.max_length, verified_matches=dict(verified), retained_before_split=sum(counts.values()),
                    reference_count_at_8192=4841, counts=dict(counts), validation_ids=sorted(held_out),
                    retained_validation_ids=sorted(retained_validation), exclusions=exclusions,
                    files={path.name: sha256(path) for path in paths})
    path = args.output / "manifest.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    print(json.dumps({key: manifest[key] for key in ("teacher_pairs", "verified_matches", "retained_before_split", "counts")}))
    print(f"Excluded {len(exclusions)} overlength examples. Manifest: {path}")


if __name__ == "__main__":
    main()
