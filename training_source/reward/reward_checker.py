"""Local binary GRPO rewards for the audited physics pilot."""
import argparse
import ast
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import operator
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
MARKER = re.compile(r"(?im)^[ \t]*(?:Final answer:|\*\*Final answer:\*\*)")
JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.I | re.S)
BRACED_EXPONENT = re.compile(r"\^\{([+-]?[0-9]+)\}")
SIMPLE_RADICAL = re.compile(r"(?<![\w.])([0-9]+)?√([0-9]+)(?![\w.])")
SYMBOL_PRODUCT = re.compile(r"(?<=[0-9])(?=[πε](?![A-Za-z_πε]))")
ASCII_MULTIPLICATION = re.compile(r"(?<=[0-9])[ \t]+[xX][ \t]+(?=[0-9])")
POSITION_PREFIX = re.compile(r"^[ \t]*x\(t\)[ \t]*=[ \t]*")
CHOICE_ALIASES = {
    ("st04-single-variable-calculus-standard-03", "second_derivative_continuous"): {
        "not continuous": "no",
    },
    ("draft03-approximation-routine-01", "transition_changes"): {
        "no change": "no", "do not change": "no", "does not change": "no",
    },
    ("st04-linear-algebra-routine-09", "area_changes"): {"does not change": "no"},
    ("st04-atomic-physics-standard-06", "more_energetic"): {
        "e3-to-e2": "E3 to E2", "e3-to-e2 leg": "E3 to E2",
        "e3-to-e1": "E3 to E1", "e3-to-e1 leg": "E3 to E1",
    },
}
MAX_FIELD = 128
MAX_COMPLETION = 250_000
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow}
NORMAL = str.maketrans({"−": "-", "×": "*", "·": "*", "π": "pi", "ε": "epsilon",
                        "μ": "u", "µ": "u", "Ω": "ohm"})
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")

# Each unit group uses the canonical unit shown first. Scale-only temperature
# conversions are used only for temperature differences.
UNIT_GROUPS = {
    "m": {"m": 1, "cm": .01, "mm": .001, "um": 1e-6, "nm": 1e-9, "km": 1000},
    "s": {"s": 1, "ms": .001, "us": 1e-6, "ns": 1e-9, "ps": 1e-12, "min": 60},
    "V": {"V": 1, "mV": .001, "uV": 1e-6, "kV": 1000},
    "A": {"A": 1, "mA": .001, "uA": 1e-6, "nA": 1e-9},
    "C": {"C": 1, "mC": .001, "uC": 1e-6, "nC": 1e-9},
    "N": {"N": 1, "mN": .001, "kN": 1000},
    "W": {"W": 1, "mW": .001, "kW": 1000},
    "eV": {"eV": 1, "meV": .001, "keV": 1000, "J": 1 / 1.602176634e-19},
    "Hz": {"Hz": 1, "kHz": 1000, "MHz": 1e6, "GHz": 1e9, "THz": 1e12, "s^-1": 1},
    "rad": {"rad": 1, "deg": math.pi / 180, "°": math.pi / 180},
    "m/s": {"m/s": 1, "cm/s": .01, "mm/s": .001, "km/s": 1000, "km/h": 1 / 3.6, "m*s^-1": 1},
    "m/s^2": {"m/s^2": 1, "cm/s^2": .01, "m*s^-2": 1},
    "V/m": {"V/m": 1, "N/C": 1, "kV/m": 1000, "V*m^-1": 1},
    "N*m^2/C": {"N*m^2/C": 1, "N*m^2*C^-1": 1, "V*m": 1},
    "kg*m^2": {"kg*m^2": 1, "g*cm^2": 1e-7},
    "kg/(m^2*s)": {"kg/(m^2*s)": 1, "kg*m^-2*s^-1": 1, "g/(m^2*s)": .001},
    "m^2/s": {"m^2/s": 1, "m^2*s^-1": 1, "km^2/s": 1e6, "cm^2/s": 1e-4},
    "kg": {"kg": 1, "g": .001, "mg": 1e-6},
    "K": {"K": 1},
    "delta_K": {"K": 1, "°C": 1, "degC": 1, "mK": .001},
    "S": {"S": 1, "mS": .001, "uS": 1e-6},
    "S/m": {"S/m": 1, "S*m^-1": 1, "S/cm": 100},
    "T": {"T": 1, "mT": .001, "uT": 1e-6, "G": 1e-4},
    "fraction": {"%": .01},
}

UNIT_FAMILIES = (
    {"m": 1, "cm": .01, "mm": .001, "um": 1e-6, "nm": 1e-9, "km": 1000, "pc": 3.09e16},
    {"s": 1, "ms": .001, "us": 1e-6, "ns": 1e-9, "ps": 1e-12, "min": 60, "h": 3600,
     "d": 86400, "day": 86400, "yr": 365.25*86400},
    {"rad": 1, "deg": math.pi/180, "°": math.pi/180, "arcsec": math.pi/648000},
    {"rad/s": 1, "rad*s^-1": 1},
    {"s^-1": 1, "1/s": 1, "Hz": 1, "Bq": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9,
     "kBq": 1e3, "MBq": 1e6, "counts/s": 1, "photons/s": 1, "daughters/s": 1, "decays/s": 1},
    {"s^-2": 1, "1/s^2": 1},
    {"m^2/s": 1, "cm^2/s": 1e-4, "mm^2/s": 1e-6, "km^2/s": 1e6, "m^2*s^-1": 1,
     "mm^2/min": 1e-6/60},
    {"m^2/s^2": 1, "km^2/s^2": 1e6, "J/kg": 1, "m^2*s^-2": 1},
    {"m/s": 1, "cm/s": .01, "mm/s": .001, "km/s": 1000, "km/h": 1000/3600,
     "m*s^-1": 1, "mm/min": .001/60},
    {"m/s^3": 1, "m*s^-3": 1},
    {"m^2": 1, "cm^2": 1e-4, "mm^2": 1e-6},
    {"nm^-1/2": 1, "nm^(-1/2)": 1, "m^-1/2": 1/math.sqrt(1e9), "m^(-1/2)": 1/math.sqrt(1e9)},
    {"kg": 1, "g": .001, "mg": 1e-6},
    {"kg/m": 1, "g/m": .001},
    {"kg/m^3": 1, "g/cm^3": 1000, "kg*m^-3": 1},
    {"kg/s": 1, "N*s/m": 1, "kg*s^-1": 1},
    {"kg*m/s": 1, "N*s": 1, "kg*m*s^-1": 1},
    {"N*m": 1, "mN*m": .001},
    {"N*m/rad": 1, "N*m*rad^-1": 1},
    {"N/m": 1, "N*m^-1": 1},
    {"Pa": 1, "kPa": 1000, "MPa": 1e6, "mPa": .001, "N/m^2": 1},
    {"Pa*s/m^3": 1, "Pa*s*m^-3": 1},
    {"L/s": 1, "L/min": 1/60, "m^3/s": 1000},
    {"J/K": 1, "kJ/K": 1000, "J*K^-1": 1},
    {"J/(K*mol)": 1, "J/(mol*K)": 1, "J*K^-1*mol^-1": 1},
    {"K/W": 1, "K/kW": .001, "°C/W": 1},
    {"W/K": 1, "kW/K": 1000, "MW/K": 1e6},
    {"W": 1, "mW": .001, "uW": 1e-6, "kW": 1000, "MW": 1e6, "J/s": 1},
    {"VA": 1, "V*A": 1, "kVA": 1000},
    {"J": 1, "kJ": 1000, "mJ": .001, "uJ": 1e-6, "nJ": 1e-9},
    {"J/m^3": 1, "nJ/m^3": 1e-9, "J*m^-3": 1},
    {"W/m^3": 1, "W*m^-3": 1},
    {"W/m^2": 1, "W*m^-2": 1, "mW/mm^2": 1000},
    {"eV": 1, "meV": .001, "keV": 1000, "MeV": 1e6, "GeV": 1e9, "J": 1/1.602176634e-19},
    {"MeV/c": 1, "GeV/c": 1000, "keV/c": .001},
    {"MeV/c^2": 1, "GeV/c^2": 1000, "keV/c^2": .001, "kg": 1/1.7826619216e-30},
    {"GeV^2": 1, "MeV^2": 1e-6},
    {"F": 1, "mF": .001, "uF": 1e-6, "nF": 1e-9, "pF": 1e-12},
    {"F/m": 1, "pF/m": 1e-12, "nF/m": 1e-9},
    {"H": 1, "mH": .001, "uH": 1e-6},
    {"ohm": 1, "kohm": 1000, "Mohm": 1e6},
    {"C": 1, "mC": .001, "uC": 1e-6, "nC": 1e-9, "pC": 1e-12},
    {"C*m": 1, "C*cm": .01},
    {"C/m^2": 1, "uC/m^2": 1e-6, "C*m^-2": 1},
    {"C/m^3": 1, "uC/m^3": 1e-6, "C*m^-3": 1},
    {"V": 1, "mV": .001, "uV": 1e-6, "kV": 1000, "J/C": 1},
    {"V/T": 1, "mV/T": .001, "uV/T": 1e-6},
    {"A": 1, "mA": .001, "uA": 1e-6, "nA": 1e-9},
    {"A/m": 1, "A*m^-1": 1},
    {"Wb": 1, "mWb": .001, "uWb": 1e-6, "nWb": 1e-9, "V*s": 1, "T*m^2": 1},
    {"T": 1, "mT": .001, "uT": 1e-6, "nT": 1e-9, "G": 1e-4},
    {"mol/m^3": 1, "mmol/L": 1, "mM": 1, "mol/L": 1000, "mol*m^-3": 1},
)
EXTRA_UNITS = {
    unit: {other: factor / family[unit] for other, factor in family.items()}
    for family in UNIT_FAMILIES for unit in family
}


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key {key}")
        obj[key] = value
    return obj


def _constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _extract(completion):
    if not isinstance(completion, str) or len(completion) > MAX_COMPLETION:
        return None
    if "</think>" in completion:
        completion = completion.split("</think>", 1)[1]
    elif "<think>" in completion:
        return None
    matches = list(MARKER.finditer(completion))
    if len(matches) > 1:
        return None
    # Without a marker, the whole answer stage must be a standalone object.
    # A JSON example in the middle of the derivation is not an answer.
    start = matches[0].end() if matches else 0
    payload = completion[start:].strip()
    if len(payload) > 4096:
        return None
    fence = JSON_FENCE.fullmatch(payload)
    if fence:
        payload = fence[1].strip()
    if not payload.startswith("{") or not payload.endswith("}"):
        return None
    try:
        return json.loads(payload, object_pairs_hook=_unique_object, parse_constant=_constant)
    except (ValueError, RecursionError):
        return None


def _normal(text):
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m[0].translate(SUPER), text)
    return text.translate(NORMAL).strip()


def _unit_key(unit):
    return re.sub(r"\s*([*/^()])\s*", r"\1", _normal(unit)).replace(" ", "*")


def _split_units(raw, unit):
    if type(raw) in (float, int):
        if unit and unit != "fraction":
            raise ValueError("Unit required")
        return str(raw), 1
    if not isinstance(raw, str) or len(raw) > MAX_FIELD:
        raise ValueError("Expected a number or a quantity string")
    text = _normal(SYMBOL_PRODUCT.sub("*", raw))
    if not unit:
        return text, 1
    options = {unit: 1, **EXTRA_UNITS.get(unit, {}), **UNIT_GROUPS.get(unit, {})}
    for label, scale in sorted(options.items(), key=lambda pair: -len(pair[0])):
        # Require a separator before physical units. Percent and degree signs
        # can appear immediately after a number.
        if label in {"%", "°"} and text.endswith(label):
            return text[:-len(label)].strip(), scale
        for match in re.finditer(r"\s+", text):
            if _unit_key(text[match.end():]) == _unit_key(label):
                return text[:match.start()], scale
    if unit == "fraction":
        return text, 1
    raise ValueError("Missing or incompatible unit")


def _expression(text, symbolic=False, variables=()):
    text = BRACED_EXPONENT.sub(r"^(\1)", text.replace("−", "-"))
    text = SIMPLE_RADICAL.sub(
        lambda match: (f"{match[1]}*" if match[1] else "") + f"sqrt({match[2]})", text
    )
    text = _normal(text).replace("^", "**")
    tree = ast.parse(text, mode="eval")
    if len(list(ast.walk(tree))) > 56:
        raise ValueError("Expression too long")
    if symbolic:
        import sympy as sp
        names = {"pi": sp.pi, **{name: sp.Symbol(name) for name in variables}}
        functions = {"sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "exp": sp.exp,
                     "ln": sp.log, "log": sp.log, "abs": sp.Abs, "erfc": sp.erfc}
    else:
        names = {"pi": math.pi, "e": math.e}
        functions = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "exp": math.exp,
                     "ln": math.log, "log": math.log, "abs": abs, "erfc": math.erfc}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value) or abs(node.value) > 1e100:
                raise ValueError("Constant out of range")
            return sp.Rational(str(node.value)) if symbolic else float(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow):
                # Limit exponents and prohibit chained symbolic powers.
                exponent = node.right
                if isinstance(exponent, ast.UnaryOp):
                    exponent = exponent.operand
                if symbolic and isinstance(exponent, ast.Name) and left.is_Rational and 0 < left <= 10:
                    return left**right
                rational_exponent = (
                    symbolic and isinstance(exponent, ast.BinOp) and isinstance(exponent.op, ast.Div)
                    and all(isinstance(part, ast.Constant) for part in (exponent.left, exponent.right))
                    and right.is_Rational and abs(right.q) <= 16
                )
                if (not isinstance(exponent, ast.Constant) and not rational_exponent
                        or abs(float(right)) > (16 if symbolic else 80)):
                    raise ValueError("Power outside supported range")
                if symbolic and not rational_exponent and not isinstance(node.left, (ast.Name, ast.Constant, ast.Call)):
                    if not left.is_Rational or max(abs(int(left.p)).bit_length(), int(left.q).bit_length()) > 512:
                        raise ValueError("Use expanded products in variable powers")
            return OPS[type(node.op)](left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in functions and len(node.args) == 1 and not node.keywords):
            value = visit(node.args[0])
            if symbolic and (value.has(sp.Function) or value.free_symbols and node.func.id in {"ln", "log"}):
                raise ValueError("Unsupported nested or variable function")
            if node.func.id == "exp" and (not symbolic or not value.free_symbols) and abs(float(value)) > 100:
                raise ValueError("Exponential outside supported range")
            return functions[node.func.id](value)
        raise ValueError("Unsupported expression")

    return visit(tree.body)


def _label(value):
    return " ".join(_normal(value).casefold().replace("-", " ").split())


@lru_cache(maxsize=256)
def _reference(text, variables):
    return _expression(text, True, variables)


def _equivalent(value, field):
    kind = field["type"]
    if kind == "choice":
        if type(value) is bool:
            value = "yes" if value else "no"
        return isinstance(value, str) and _label(value) in {_label(x) for x in field["accept"]}
    if kind in {"axis", "orthogonal_basis"}:
        vectors = [value] if kind == "axis" else value
        if not isinstance(vectors, list) or len(vectors) != (1 if kind == "axis" else 2):
            return False
        normalized = []
        for vector in vectors:
            if not isinstance(vector, list) or len(vector) != 3:
                return False
            components = [_expression(_split_units(part, None)[0]) for part in vector]
            length = math.hypot(*components)
            if not math.isfinite(length) or length == 0:
                return False
            normalized.append([component / length for component in components])
        if kind == "axis":
            direction = field["values"]
            cosine = sum(a*b for a, b in zip(normalized[0], direction)) / math.hypot(*direction)
            return abs(abs(cosine) - 1) <= 1e-7
        normal = field["normal"]
        in_plane = all(abs(sum(a*b for a, b in zip(v, normal))) <= 1e-6 for v in normalized)
        dot = sum(a*b for a, b in zip(*normalized))
        return in_plane and abs(dot) <= 1e-6
    if kind == "vector":
        return isinstance(value, list) and len(value) == len(field["values"]) and all(
            _equivalent(part, {"type": "number", "value": target, "atol": field.get("atol", 1e-10)})
            for part, target in zip(value, field["values"], strict=True))
    expression, scale = _split_units(value, field.get("unit"))
    if kind in {"symbolic", "exact"}:
        import sympy as sp
        variables = tuple(field.get("variables", ()))
        parsed = _expression(expression, True, variables)
        expected = _reference(field["expression"], variables)
        if scale != 1:
            parsed *= sp.Rational(str(scale))
        return bool(sp.cancel(parsed - expected) == 0)
    if kind == "integer" and re.fullmatch(r"[+-]?\d+\s+(?:turns?|sheets?)", expression):
        expression = expression.split()[0]
    actual = _expression(expression) * scale
    if type(actual) not in (int, float) or not math.isfinite(actual):
        return False
    if kind == "integer":
        return actual == field["value"]
    return any(abs(actual - target) <= field["atol"] + 1e-14 * abs(target)
               for target in (field["value"], *field.get("alternatives", ())))


def render_prompt(row):
    template = {}
    instructions = []
    for key, field in row["fields"].items():
        kind = field["type"]
        unit = field.get("unit")
        hint = field["hint"]
        if unit and unit != "fraction":
            canonical = "K" if unit == "delta_K" else unit
            options = {canonical: 1, **EXTRA_UNITS.get(unit, {}), **UNIT_GROUPS.get(unit, {})}
            requested = re.search(r"\bin ([^, ]+)", hint)
            display_unit = requested[1] if requested and requested[1] in options else canonical
            kind_label = "expression" if kind in {"exact", "symbolic"} else "number"
            template[key] = f"<{kind_label}> {display_unit}"
        elif kind in {"vector", "axis"}:
            template[key] = [f"<component {index}>" for index in range(1, 1 + len(field["values"]))]
        elif kind == "orthogonal_basis":
            template[key] = [["<x1>", "<y1>", "<z1>"], ["<x2>", "<y2>", "<z2>"]]
        elif unit == "fraction":
            template[key] = "<fraction>"
        else:
            label = {"integer": "integer", "choice": "category", "exact": "expression",
                     "symbolic": "expression", "number": "number"}
            template[key] = f"<{label[kind]}>"
        instructions.append(f"- {key}: {hint}")
    return (
        row["question"] + "\n\nShowing your work is optional. End with one final answer block "
        "using exactly the keys shown below. Replace every placeholder with your answer.\n"
        + "Final answer: " + json.dumps(template, ensure_ascii=False) + "\n"
        + "\n".join(instructions)
        + "\nUse quoted strings for quantities with units and expressions, explicit multiplication (*), "
        "and JSON arrays for vectors."
    )


@dataclass(frozen=True)
class Grade:
    reward: int
    reason: str
    failed_fields: tuple[str, ...] = ()


class RewardChecker:
    def __init__(self, path=ROOT / "reward_keys_500.jsonl"):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.rows = {row["id"]: row for row in rows}
        if len(self.rows) != len(rows):
            raise ValueError("Duplicate question ID")

    def score(self, question_id, completion):
        fields = self.rows[question_id]["fields"]
        answer = _extract(completion)
        if answer is None:
            return Grade(0, "missing_or_invalid_final_json")
        if not isinstance(answer, dict) or set(answer) != set(fields):
            return Grade(0, "wrong_fields")
        failed = []
        for key, field in fields.items():
            value = answer[key]
            if isinstance(value, str) and len(value) <= MAX_FIELD:
                field_id = (question_id, key)
                if field["type"] == "choice":
                    value = CHOICE_ALIASES.get(field_id, {}).get(value.strip().casefold(), value)
                elif field["type"] in {"number", "symbolic", "exact", "integer"}:
                    value = ASCII_MULTIPLICATION.sub("*", value)
                    if field_id == ("ordinary-differential-equations-03-01", "position"):
                        value = POSITION_PREFIX.sub("", value)
            try:
                valid = _equivalent(value, field)
            except (ValueError, SyntaxError, TypeError, ArithmeticError, RecursionError):
                valid = False
            if not valid:
                failed.append(key)
        return Grade(0, "incorrect", tuple(failed)) if failed else Grade(1, "correct")

    def batch_reward(self, question_ids, completions):
        return [self.score(qid, text).reward for qid, text in zip(question_ids, completions, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", action="store_true", help="Write all 50 rollout prompts as JSONL.")
    args = parser.parse_args()
    checker = RewardChecker()
    if args.prompts:
        for question_id, row in checker.rows.items():
            print(json.dumps({"id": question_id, "prompt": render_prompt(row)}))
        return
    for line in sys.stdin:
        if line.strip():
            record = json.loads(line)
            grade = checker.score(record["id"], record["completion"])
            print(json.dumps({"id": record["id"], **vars(grade)}))


if __name__ == "__main__":
    main()
