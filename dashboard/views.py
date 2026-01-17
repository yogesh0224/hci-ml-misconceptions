# dashboard/views.py

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta

from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from submissions.models import MisconceptionLabel, Submission

# Baseline (rule-based)
from submissions.ml_baseline import predict_label_and_confidence

# ML model (trainable)
from mlapi.model_utils import load_model, predict_one, train_model_from_db
from mlapi.models import MLConfig
from mlapi.counterfactuals import generate_counterfactual


# ----------------------------
# Teacher Inbox
# ----------------------------
def teacher_inbox(request):
    """
    List submissions with actions. Supports study filter:
    /teacher/inbox/?condition=all|ml_on|ml_off
    """
    condition = request.GET.get("condition", "all")
    qs = Submission.objects.all().order_by("-created_at")

    if condition in ["ml_on", "ml_off"]:
        qs = qs.filter(study_condition=condition)

    labels = MisconceptionLabel.objects.all().order_by("title")
    return render(
        request,
        "dashboard/teacher_inbox.html",
        {"submissions": qs, "labels": labels, "condition": condition},
    )


# ----------------------------
# Human-in-the-loop actions
# ----------------------------
@require_POST
def set_action(request, submission_id: int):
    """
    Accept / Correct / Unclear.
    Also logs timing (start/end) for study mode.
    """
    sub = get_object_or_404(Submission, id=submission_id)
    action = request.POST.get("action")

    # If teacher acts without opening detail page, assume review starts now
    if sub.review_started_at is None:
        sub.review_started_at = timezone.now()

    if action == "accepted":
        sub.teacher_action = "accepted"
    elif action == "unclear":
        sub.teacher_action = "unclear"
        sub.true_label = None
    elif action == "corrected":
        label_id = request.POST.get("label_id")
        if label_id:
            sub.true_label = get_object_or_404(MisconceptionLabel, id=label_id)
            sub.teacher_action = "corrected"

    sub.review_completed_at = timezone.now()
    sub.save()
    return redirect("teacher_inbox")


# ----------------------------
# Baseline predictions
# ----------------------------
@require_POST
def run_predictions(request):
    """
    Runs heuristic baseline predictions and stores predicted_label + confidence.
    """
    labels_by_slug = {l.name: l for l in MisconceptionLabel.objects.all()}
    subs = Submission.objects.all()

    updated = 0
    for s in subs:
        slug, conf = predict_label_and_confidence(s.code)
        if slug and slug in labels_by_slug:
            s.predicted_label = labels_by_slug[slug]
            s.predicted_confidence = conf
        else:
            s.predicted_label = None
            s.predicted_confidence = None

        # baseline doesn't set these
        s.predicted_explanation = None
        s.counterfactual = None
        s.is_uncertain = False
        s.save()
        updated += 1

    messages.success(request, f"Updated {updated} submissions with baseline predictions.")
    return redirect("teacher_inbox")


# ----------------------------
# ML train/predict from UI
# ----------------------------
@require_POST
def train_model_view(request):
    msg = train_model_from_db(min_samples=10)
    if msg.lower().startswith("trained"):
        messages.success(request, msg)
    else:
        messages.error(request, msg)
    return redirect("teacher_inbox")


@require_POST
def predict_with_model_view(request):
    """
    Predict with trained ML model, store:
    - predicted_label, predicted_confidence
    - is_uncertain (using MLConfig threshold)
    - predicted_explanation (hidden if uncertain)
    - counterfactual
    """
    model = load_model()
    if model is None:
        messages.error(request, "No trained model found. Click 'Train ML model' first.")
        return redirect("teacher_inbox")

    cfg, _ = MLConfig.objects.get_or_create(id=1)
    thr = cfg.uncertainty_threshold

    labels_by_slug = {l.name: l for l in MisconceptionLabel.objects.all()}
    updated = 0

    for s in Submission.objects.all():
        slug, conf, expl = predict_one(model, s.code)

        s.predicted_label = labels_by_slug.get(slug)
        s.predicted_confidence = conf

        s.is_uncertain = conf < thr

        # If uncertain, avoid persuasive detailed explanation
        if s.is_uncertain:
            s.predicted_explanation = [
                {
                    "feature": "_uncertain",
                    "human": "Model is unsure about this prediction. Please rely on your judgment.",
                    "value": None,
                    "contribution": None,
                }
            ]
        else:
            s.predicted_explanation = expl

        # Counterfactual suggestion (safe template-based)
        s.counterfactual = generate_counterfactual(slug)

        s.save()
        updated += 1

    messages.success(
        request,
        f"Updated {updated} submissions using ML model. (uncertainty threshold={thr:.2f})",
    )
    return redirect("teacher_inbox")


# ----------------------------
# Submission detail (study logging + counterfactual exposure logging)
# ----------------------------
def submission_detail(request, submission_id: int):
    sub = get_object_or_404(Submission, id=submission_id)

    changed = False

    # Mark review start once
    if sub.review_started_at is None:
        sub.review_started_at = timezone.now()
        changed = True

    # Log that the counterfactual was viewed (E5)
    if sub.counterfactual and not getattr(sub, "counterfactual_viewed", False):
        sub.counterfactual_viewed = True
        changed = True

    if changed:
        sub.save()

    labels = MisconceptionLabel.objects.all().order_by("title")
    return render(request, "dashboard/submission_detail.html", {"s": sub, "labels": labels})


# ----------------------------
# Summary helpers (defensive normalization)
# ----------------------------
def _normalize_eval_results(eval_results: dict | None) -> dict | None:
    if not eval_results:
        return None

    # Ensure lists
    eval_results["labels"] = list(eval_results.get("labels", []))
    eval_results["per_class"] = list(eval_results.get("per_class", []))

    # Support either "confusion_table" or "confusion_rows"
    if "confusion_table" not in eval_results and "confusion_rows" in eval_results:
        # Convert [{"true": t, "row": [...]}, ...] -> [(t, [...]), ...]
        fixed = []
        for item in eval_results["confusion_rows"]:
            t = item.get("true")
            row = item.get("row", [])
            if isinstance(row, int):
                row = [row]
            else:
                row = list(row)
            fixed.append((t, row))
        eval_results["confusion_table"] = fixed

    # Normalize confusion_table rows to always be iterable lists
    fixed_conf = []
    for t, row in list(eval_results.get("confusion_table", [])):
        if isinstance(row, int):
            row = [row]
        else:
            row = list(row)
        fixed_conf.append((t, row))
    eval_results["confusion_table"] = fixed_conf

    # Version (for debugging whether reload worked)
    eval_results.setdefault("version", "UNKNOWN_EVAL_VERSION")

    return eval_results


# ----------------------------
# Summary (distribution + disagreements + confusion + evaluation)
# ----------------------------
def teacher_summary(request):
    subs = Submission.objects.all()

    total = subs.count()
    reviewed = subs.exclude(teacher_action="unreviewed").count()

    pred_counts = Counter(
        (s.predicted_label.title if s.predicted_label else "—") for s in subs
    ).most_common()

    true_counts = Counter(
        (s.true_label.title if s.true_label else "—") for s in subs
    ).most_common()

    disagreements = []
    # Confusion-style breakdown (Pred -> True counts), as plain dicts
    confusion = {}

    labeled_subs = subs.exclude(true_label=None)
    for s in labeled_subs:
        pred = s.predicted_label.title if s.predicted_label else "—"
        true = s.true_label.title

        if pred not in confusion:
            confusion[pred] = {}
        confusion[pred][true] = confusion[pred].get(true, 0) + 1

    # ---- CRITICAL: Force reload of eval_utils so Windows cache can't keep old code ----
    import importlib
    import mlapi.eval_utils as eval_utils
    importlib.reload(eval_utils)
    compute_metrics = eval_utils.compute_metrics
    # -------------------------------------------------------------------------------

    eval_results = None
    if labeled_subs.exists():
        true_list = [s.true_label.title for s in labeled_subs]
        pred_list = [(s.predicted_label.title if s.predicted_label else "—") for s in labeled_subs]
        eval_results = compute_metrics(true=true_list, pred=pred_list)
        eval_results = _normalize_eval_results(eval_results)

    context = {
        "total": total,
        "reviewed": reviewed,
        "accepted": subs.filter(teacher_action="accepted").count(),
        "corrected": subs.filter(teacher_action="corrected").count(),
        "unclear": subs.filter(teacher_action="unclear").count(),
        "pred_counts": pred_counts,
        "true_counts": true_counts,
        "disagreements": disagreements[:20],
        "confusion": confusion,
        "eval_results": eval_results,
    }
    return render(request, "dashboard/teacher_summary.html", context)


# ----------------------------
# Study results (ML On vs Off) + uncertainty effects
# ----------------------------
def _seconds(dt: timedelta) -> float:
    return dt.total_seconds()


def study_results(request):
    subs = Submission.objects.all()

    def summarize(condition: str):
        qs = subs.filter(study_condition=condition)

        completed = qs.exclude(review_started_at=None).exclude(review_completed_at=None)
        n_total = qs.count()
        n_completed = completed.count()

        times = [_seconds(s.review_completed_at - s.review_started_at) for s in completed]
        avg_time = (sum(times) / len(times)) if times else None

        accepted = completed.filter(teacher_action="accepted").count()
        corrected = completed.filter(teacher_action="corrected").count()
        unclear = completed.filter(teacher_action="unclear").count()

        labeled = completed.exclude(true_label=None)
        correct = 0
        for s in labeled:
            pred = s.predicted_label.title if s.predicted_label else "—"
            true = s.true_label.title
            if pred == true:
                correct += 1
        acc = (correct / labeled.count()) if labeled.count() else None

        return {
            "condition": condition,
            "total": n_total,
            "completed": n_completed,
            "completion_rate": (n_completed / n_total) if n_total else 0.0,
            "avg_time_sec": avg_time,
            "accepted": accepted,
            "corrected": corrected,
            "unclear": unclear,
            "accuracy": acc,
        }

    on = summarize("ml_on")
    off = summarize("ml_off")

    ml_on_completed = (
        Submission.objects.filter(study_condition="ml_on")
        .exclude(review_started_at=None)
        .exclude(review_completed_at=None)
    )

    uncertain_qs = ml_on_completed.filter(is_uncertain=True)
    confident_qs = ml_on_completed.filter(is_uncertain=False)

    def action_breakdown(qs):
        return {
            "n": qs.count(),
            "accepted": qs.filter(teacher_action="accepted").count(),
            "corrected": qs.filter(teacher_action="corrected").count(),
            "unclear": qs.filter(teacher_action="unclear").count(),
        }

    uncertainty_breakdown = {
        "uncertain": action_breakdown(uncertain_qs),
        "confident": action_breakdown(confident_qs),
    }

    return render(
        request,
        "dashboard/study_results.html",
        {"on": on, "off": off, "uncertainty": uncertainty_breakdown},
    )
