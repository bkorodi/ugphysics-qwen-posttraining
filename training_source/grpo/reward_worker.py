"""Score four answer-stage strings in the checker's pinned CPU environment."""
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys

from protocol import GROUP


def main():
    keys = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(keys.parent))
    from reward_checker import RewardChecker

    if version("sympy") != "1.13.2":
        raise RuntimeError("Reward worker requires the validated SymPy 1.13.2")
    checker = RewardChecker(keys)
    for line in sys.stdin:
        record = json.loads(line)
        qid, completions = record["id"], record["completions"]
        if len(completions) != GROUP or not all(isinstance(c, str) for c in completions):
            raise ValueError("Reward worker expects four completions")
        print(json.dumps(dict(id=qid, grades=[asdict(checker.score(qid, c)) for c in completions])), flush=True)


if __name__ == "__main__":
    main()
