"""Recompute the published tables from the archived per-question verdicts."""
import argparse
import csv
from collections import Counter
from math import comb
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
UG_MODELS = {
    "off": "Released, thinking off",
    "on": "Released, thinking on",
    "sft": "Rank-64 SFT at 0.5",
    "grpo": "SFT + FLA GRPO at 1.0",
}
TRANSFER_MODELS = {
    "base_off": UG_MODELS["off"],
    "base_on": UG_MODELS["on"],
    "r16_on": "Rank-16 SFT at 0.5",
    "r64_on": UG_MODELS["sft"],
    "grpo_epoch1_full_on": UG_MODELS["grpo"],
}


def read_by_model(filename):
    data = {}
    with (DATA / filename).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            model = data.setdefault(row["model"], {})
            question = row["question_id"]
            if question in model:
                raise ValueError(f"{filename}: repeated question {question} for {row['model']}")
            model[question] = row
    if not data or any(len(arm) != 500 for arm in data.values()):
        raise ValueError(f"{filename}: expected 500 rows per model")
    reference = next(iter(data.values())).keys()
    if any(arm.keys() != reference for arm in data.values()):
        raise ValueError(f"{filename}: model arms do not share question IDs")
    return data


def count_binary(rows, field):
    values = Counter(row[field] for row in rows)
    if values.keys() - {"0", "1", ""}:
        raise ValueError(f"Unexpected label in {field}: {values}")
    return f"{values['1']}/{values['1'] + values['0']}"


def print_table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def paired(first, second, field, correct, excluded):
    wins = losses = count = 0
    for question, response in first.items():
        left = response[field]
        right = second[question][field]
        if left in excluded or right in excluded:
            continue
        count += 1
        wins += right == correct and left != correct
        losses += left == correct and right != correct
    changed = wins + losses
    probability = min(1.0, 2 * sum(comb(changed, k) for k in range(min(wins, losses) + 1)) / 2**changed)
    return count, wins, losses, f"{probability:.4g}"


def ugphysics():
    data = read_by_model("ugphysics_grades.csv")
    if data.keys() != UG_MODELS.keys():
        raise ValueError("Expected exactly four main UGPhysics arms")
    if any(row["blind_verdict"] not in {"correct", "incorrect", "unscorable"}
           for arm in data.values() for row in arm.values()):
        raise ValueError("Unexpected blind verdict")
    common = set.intersection(*[
        {q for q, r in arm.items() if r["blind_verdict"] != "unscorable"}
        for arm in data.values()
    ])
    rows = []
    agreement = []
    for key, name in UG_MODELS.items():
        arm = data[key]
        scores = Counter(row["blind_verdict"] for row in arm.values())
        rows.append((name, count_binary(arm.values(), "strict_correct"),
                     count_binary(arm.values(), "earlier_correct"), f"{scores['correct']}/{len(arm)}",
                     scores["unscorable"],
                     f"{sum(arm[q]['blind_verdict'] == 'correct' for q in common)}/{len(common)}"))
        comparable = [r for r in arm.values() if r["earlier_correct"] and r["blind_verdict"] != "unscorable"]
        yes_only = sum(r["blind_verdict"] == "correct" and r["earlier_correct"] == "0" for r in comparable)
        legacy_only = sum(r["blind_verdict"] == "incorrect" and r["earlier_correct"] == "1" for r in comparable)
        agreement.append((name, len(comparable) - yes_only - legacy_only, len(comparable), yes_only, legacy_only))
    print("## UGPhysics")
    print_table(("Model", "Strict rule", "Earlier review", "Claude blind review", "Unscorable", "Claude common subset"), rows)
    print_table(("Model", "Agreement", "Comparable", "Claude only correct", "Earlier only correct"), agreement)
    comparisons = [
        ("Released off to on", "off", "on"), ("Released on to SFT", "on", "sft"), ("SFT to GRPO", "sft", "grpo")
    ]
    rows = []
    for name, first, second in comparisons:
        for judge, field, mark, excluded in (
            ("Earlier", "earlier_correct", "1", {""}),
            ("Claude", "blind_verdict", "correct", {"unscorable"}),
        ):
            rows.append((name, judge, *paired(data[first], data[second], field, mark, excluded)))
    print_table(("Comparison", "Review", "Comparable pairs", "Later wins", "Earlier wins", "Exact paired p"), rows)


def transfer():
    math = read_by_model("math500_grades.csv")
    arc = read_by_model("arc_challenge_grades.csv")
    if math.keys() != TRANSFER_MODELS.keys() or arc.keys() != TRANSFER_MODELS.keys():
        raise ValueError("Expected five model arms for each transfer benchmark")
    print("## Transfer benchmarks")
    print_table(("Model", "MATH500", "ARC-Challenge"), [
        (name, count_binary(math[key].values(), "correct"), count_binary(arc[key].values(), "correct"))
        for key, name in TRANSFER_MODELS.items()
    ])


def variants():
    print("## Additional UGPhysics variants")
    data = read_by_model("ugphysics_additional_variants.csv")
    print_table(("Model", "Strict rule", "Earlier review"), [
        (key, count_binary(arm.values(), "strict_correct"), count_binary(arm.values(), "earlier_correct"))
        for key, arm in data.items()
    ])


def strengths():
    data = read_by_model("ugphysics_sft_strength_grades.csv")
    print("## SFT adapter strength and earlier 2K evaluation")
    rows = []
    for model in ("r16_quarter_a4k", "r16_half_a4k", "r16_three_quarters_a4k", "r64_half_a4k", "base", "r16", "r64"):
        arm = data[model]
        settings = next(iter(arm.values()))
        name = "Released" if model == "base" else f"Rank-{settings['rank']} SFT"
        cap_hits = sum(row["stop_type"] == "answer_cap" for row in arm.values())
        rows.append((name, settings["adapter_strength"] or "-", settings["answer_cap"],
                     count_binary(arm.values(), "strict_correct"),
                     count_binary(arm.values(), "earlier_correct"), cap_hits))
    print_table(("Model", "Strength", "Answer cap", "Strict rule", "Earlier review", "Cap hits"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="all", choices=("all", "ugphysics", "transfer", "variants", "strengths"))
    args = parser.parse_args()
    for key, summary in (("ugphysics", ugphysics), ("transfer", transfer), ("variants", variants), ("strengths", strengths)):
        if args.benchmark in ("all", key):
            summary()
