"""Read Qwen3.5's byte-level BPE on a host without the tokenizers wheel."""
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
           r"|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def unicode_ranges():
    categories = {kind: [] for kind in "LMN"}
    for value in range(0x110000):
        kind = unicodedata.category(chr(value))[0]
        if kind in categories:
            ranges = categories[kind]
            if ranges and ranges[-1][1] == value - 1:
                ranges[-1][1] = value
            else:
                ranges.append([value, value])
    return {kind: "".join(chr(first) if first == last else chr(first) + "-" + chr(last)
                          for first, last in ranges) for kind, ranges in categories.items()}


class QwenBPE:
    def __init__(self, path: Path):
        config = json.loads(path.read_bytes())
        split, byte_level = config["pre_tokenizer"]["pretokenizers"]
        model = config["model"]
        if not (config["normalizer"] == {"type": "NFC"} and split["pattern"]["Regex"] == PATTERN
                and split["behavior"] == "Isolated" and not split["invert"]
                and byte_level["type"] == "ByteLevel" and not byte_level["use_regex"]
                and not byte_level["add_prefix_space"] and model["type"] == "BPE"
                and not any(model[key] for key in ("byte_fallback", "ignore_merges", "dropout",
                                                  "continuing_subword_prefix", "end_of_word_suffix"))):
            raise ValueError("Unexpected Qwen BPE configuration")
        ranges = unicode_ranges()
        pattern = re.sub(r"\\p\{([LMN])\}", lambda m: ranges[m[1]], PATTERN)
        for group in ("N",):
            pattern = pattern.replace("|" + ranges[group] + "|", "|[" + ranges[group] + "]|")
        self.parts = re.compile(pattern)
        self.added = {}
        for token in config["added_tokens"]:
            if any(token[key] for key in ("single_word", "lstrip", "rstrip", "normalized")):
                raise ValueError("Unexpected Qwen added token configuration")
            self.added[token["content"]] = token["id"]
        self.special = re.compile("(" + "|".join(re.escape(s) for s in sorted(self.added, key=len, reverse=True)) + ")")
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        extra = iter(range(256, 512))
        self.byte_chars = {value: chr(value if value in visible else next(extra)) for value in range(256)}
        self.vocab = model["vocab"]
        self.ranks = {tuple(merge.split(" ") if isinstance(merge, str) else merge): rank
                      for rank, merge in enumerate(model["merges"])}

    @lru_cache(maxsize=65536)
    def encode_part(self, piece):
        symbols = [self.byte_chars[value] for value in piece.encode()]
        while len(symbols) > 1:
            best_rank = len(self.ranks)
            best_index = None
            for index, pair in enumerate(zip(symbols, symbols[1:])):
                rank = self.ranks.get(pair, best_rank)
                if rank < best_rank:
                    best_rank, best_index = rank, index
            if best_index is None:
                break
            symbols[best_index:best_index + 2] = ["".join(symbols[best_index:best_index + 2])]
        return tuple(self.vocab[symbol] for symbol in symbols)

    def encode(self, text):
        ids = []
        for segment in self.special.split(text):
            if segment in self.added:
                ids.append(self.added[segment])
            else:
                segment = unicodedata.normalize("NFC", segment)
                for match in self.parts.finditer(segment):
                    ids.extend(self.encode_part(match[0]))
        return ids
