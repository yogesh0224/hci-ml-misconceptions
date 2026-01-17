# mlapi/explain.py
from typing import Dict, List, Tuple

# Only show *human-meaningful* features in explanations (hide proxy/noise features)
EXPLAINABLE_FEATURES = {
    "has_for",
    "has_while",
    "has_range",
    "has_break",
    "has_continue",
    "has_plus_equal",
    "has_minus_equal",
    "has_eq_plus_num",
    "has_eq_minus_num",
    "has_le",
    "has_ge",
    "has_lt",
    "has_gt",
    "mentions_total",
    "mentions_count",
}

FEATURE_DESCRIPTIONS = {
    "has_for": "Uses a for-loop structure",
    "has_while": "Uses a while-loop structure",
    "has_range": "Uses range(...) to control loop bounds",
    "has_break": "Stops the loop early using 'break'",
    "has_continue": "Skips part of the loop using 'continue'",
    "has_plus_equal": "Updates a variable incrementally (+=)",
    "has_minus_equal": "Decrements a variable (-=)",
    "has_eq_plus_num": "Updates a variable step-by-step (x = x + 1)",
    "has_eq_minus_num": "Updates a variable step-by-step (x = x - 1)",
    "has_le": "Uses an inclusive loop bound (≤)",
    "has_ge": "Uses an inclusive loop bound (≥)",
    "has_lt": "Uses a strict loop bound (<)",
    "has_gt": "Uses a strict loop bound (>)",
    "mentions_total": "Uses an accumulator variable (total/sum)",
    "mentions_count": "Uses a counter variable (count)",
}

LABEL_RATIONALES = {
    "break_continue_misuse": (
        "The model associated skipping or stopping loop execution with common misunderstandings "
        "of break/continue behavior."
    ),
    "off_by_one": "The model associated loop bounds and range usage with off-by-one errors.",
    "incorrect_variable_update": (
        "The model detected patterns where the loop variable update may not behave as expected."
    ),
    "incorrect_loop_condition": (
        "The model detected loop conditions that may prevent the loop from executing as intended."
    ),
    "wrong_accumulator_initialization": (
        "The model detected accumulator patterns with potentially incorrect initialization."
    ),
}

def label_rationale(pred_slug: str) -> str:
    return LABEL_RATIONALES.get(
        pred_slug,
        "The model matched this code to patterns seen in similar misconception examples."
    )

def top_feature_contributions(pipeline, x_dict: Dict[str, float], pred_slug: str, k: int = 3):
    """
    Returns top-k *human-meaningful* features contributing to predicted class, based on
    (feature_value * class_weight). Works for LogisticRegression in the pipeline.
    """
    vec = pipeline.named_steps["vec"]
    clf = pipeline.named_steps["clf"]

    # Transform single example to vector
    X = vec.transform([x_dict])  # sparse row
    feature_names = vec.get_feature_names_out()

    # Find class index
    classes = list(clf.classes_)
    if pred_slug not in classes:
        return []

    class_idx = classes.index(pred_slug)

    # coef_ shape: (n_classes, n_features) or (1, n_features) for binary
    coefs = clf.coef_
    if coefs.shape[0] == 1:
        # binary case: interpret coef as weights for classes_[1]
        if pred_slug == classes[0]:
            weights = -coefs[0]
        else:
            weights = coefs[0]
    else:
        weights = coefs[class_idx]

    # Compute contributions for nonzero entries only (and only explainable features)
    row = X.tocsr()
    idxs = row.indices
    vals = row.data

    contribs: List[Tuple[str, float, float]] = []
    for j, v in zip(idxs, vals):
        fname = feature_names[j]
        if fname not in EXPLAINABLE_FEATURES:
            continue

        w = float(weights[j])
        c = float(v) * w
        contribs.append((fname, c, float(v)))

    if not contribs:
        return []

    # Sort by contribution descending (positive “reasons for” the class)
    contribs.sort(key=lambda t: t[1], reverse=True)

    # Take top k positive contributions; if none, take top absolute as fallback
    top = [t for t in contribs if t[1] > 0][:k]
    if len(top) < k:
        contribs.sort(key=lambda t: abs(t[1]), reverse=True)
        top = contribs[:k]

    out = []
    for fname, contrib, fval in top:
        human = FEATURE_DESCRIPTIONS.get(fname, fname)
        out.append({
            "feature": fname,
            "human": human,
            "value": fval,
            "contribution": contrib,
        })
    return out
