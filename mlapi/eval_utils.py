from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Any


def safe_div(a: float, b: float) -> float:
    return (a / b) if b else 0.0


def compute_metrics(true: List[str], pred: List[str]) -> Dict[str, Any]:
    labels = sorted(set(true) | set(pred))

    confusion = defaultdict(Counter)
    for t, p in zip(true, pred):
        confusion[t][p] += 1

    total = len(true)
    correct = sum(1 for t, p in zip(true, pred) if t == p)
    accuracy = safe_div(correct, total)

    per_class = []
    for lab in labels:
        tp = confusion[lab][lab]
        fp = sum(confusion[t][lab] for t in labels if t != lab)
        fn = sum(confusion[lab][p] for p in labels if p != lab)

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)

        support = sum(confusion[lab][p] for p in labels)
        per_class.append(
            {
                "label": lab,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    # tuple format for template: (true_label, [counts...])
    confusion_table: List[Tuple[str, List[int]]] = []
    for t in labels:
        row = [int(confusion[t][p]) for p in labels]
        confusion_table.append((t, row))

    # dict format (optional)
    confusion_rows = [{"true": t, "row": row} for t, row in confusion_table]

    return {
        "version": "EVAL_UTILS_V2_2026-01-17",
        "labels": labels,
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "per_class": per_class,
        "confusion_table": confusion_table,
        "confusion_rows": confusion_rows,
    }