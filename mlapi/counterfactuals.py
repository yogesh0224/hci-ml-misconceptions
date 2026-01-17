from typing import Optional, Dict

COUNTERFACTUAL_TEMPLATES = {
    "break_continue_misuse": {
        "feature": "has_continue",
        "description": "Remove or replace 'continue' so the loop executes fully.",
        "example": "Try removing the 'continue' statement and observe the output."
    },
    "off_by_one": {
        "feature": "has_range",
        "description": "Adjust loop bounds so the end value is included.",
        "example": "Change range(1, 10) to range(1, 11)."
    },
    "incorrect_variable_update": {
        "feature": "has_plus_equal",
        "description": "Ensure the loop variable updates correctly each iteration.",
        "example": "Add i += 1 inside the loop."
    },
    "incorrect_loop_condition": {
        "feature": "has_lt",
        "description": "Modify the loop condition so it can execute.",
        "example": "Check whether the starting value satisfies the condition."
    },
    "wrong_accumulator_initialization": {
        "feature": "mentions_total",
        "description": "Initialize the accumulator with a neutral value.",
        "example": "Start total = 0 instead of total = 1."
    },
}

def generate_counterfactual(pred_slug: str) -> Optional[Dict]:
    """
    Returns a human-readable counterfactual suggestion for a predicted label.
    """
    return COUNTERFACTUAL_TEMPLATES.get(pred_slug)
