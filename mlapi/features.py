import re
from typing import Dict

def featurize(code: str) -> Dict[str, float]:
    c = code.lower()

    def has(pat: str) -> float:
        return 1.0 if re.search(pat, c) else 0.0

    feats = {
        "has_for": has(r"\bfor\b"),
        "has_while": has(r"\bwhile\b"),
        "has_range": has(r"range\s*\("),
        "has_break": has(r"\bbreak\b"),
        "has_continue": has(r"\bcontinue\b"),
        "has_plus_equal": 1.0 if "+=" in c else 0.0,
        "has_minus_equal": 1.0 if "-=" in c else 0.0,
        "has_eq_plus_num": has(r"\w+\s*=\s*\w+\s*\+\s*\d+"),
        "has_eq_minus_num": has(r"\w+\s*=\s*\w+\s*-\s*\d+"),
        "has_le": 1.0 if "<=" in c else 0.0,
        "has_ge": 1.0 if ">=" in c else 0.0,
        "has_lt": 1.0 if "<" in c else 0.0,
        "has_gt": 1.0 if ">" in c else 0.0,
        "mentions_total": has(r"\b(total|sum)\b"),
        "mentions_count": has(r"\bcount\b"),
        "len_chars": float(len(code)),
        "num_lines": float(code.count("\n") + 1),
    }
    return feats
