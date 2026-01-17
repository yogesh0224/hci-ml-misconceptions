import re
from typing import Tuple, Optional

def predict_label_and_confidence(code: str) -> Tuple[Optional[str], float]:
    """
    Returns (label_slug, confidence).
    label_slug must match MisconceptionLabel.name (SlugField).
    This is a baseline heuristic model; confidence is a rough proxy.
    """
    c = code.strip().lower()

    # break/continue misuse signals
    if "break" in c:
        return ("break_continue_misuse", 0.70)
    if "continue" in c:
        return ("break_continue_misuse", 0.65)

    # while loop issues
    if "while" in c:
        # missing update heuristic: while exists but no += or = ... + ...
        has_update = ("+=" in c) or bool(re.search(r"\w+\s*=\s*\w+\s*\+\s*\d+", c))
        if not has_update:
            return ("incorrect_variable_update", 0.75)

        # condition likely never met: i=10; while i < 5
        # crude: find pattern "i = number" and "while i < number"
        m_init = re.search(r"(\w+)\s*=\s*(\d+)", c)
        m_cond = re.search(r"while\s+(\w+)\s*([<>]=?)\s*(\d+)", c)
        if m_init and m_cond and m_init.group(1) == m_cond.group(1):
            var = m_init.group(1)
            init = int(m_init.group(2))
            op = m_cond.group(2)
            bound = int(m_cond.group(3))
            if (op in ["<", "<="] and init > bound) or (op in [">", ">="] and init < bound):
                return ("incorrect_loop_condition", 0.70)

    # accumulator init (very rough)
    if re.search(r"\b(total|sum)\s*=\s*1\b", c) or re.search(r"\bcount\s*=\s*1\b", c):
        return ("wrong_accumulator_initialization", 0.65)

    # off-by-one patterns in range(...)
    if "range(" in c:
        # common: range(1,10) expected 1..10
        if re.search(r"range\(\s*1\s*,\s*10\s*\)", c):
            return ("off_by_one", 0.70)
        # range(10) with print(i+1) suggests confusion
        if re.search(r"range\(\s*10\s*\)", c) and ("+1" in c):
            return ("off_by_one", 0.60)

    # default: unknown
    return (None, 0.0)
