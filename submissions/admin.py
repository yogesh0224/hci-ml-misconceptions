from django.contrib import admin
from .models import MisconceptionLabel, Submission

@admin.register(MisconceptionLabel)
class MisconceptionLabelAdmin(admin.ModelAdmin):
    list_display = ("title", "name")
    search_fields = ("title", "name")


@admin.register(Submission)
class SubmissionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "study_condition",
        "teacher_action",
        "predicted_label",
        "predicted_confidence",
        "is_uncertain",
        "counterfactual_viewed",
        "created_at",
    )
    list_filter = ("study_condition", "teacher_action", "is_uncertain", "counterfactual_viewed")
    search_fields = ("code",)

    readonly_fields = (
        "predicted_label",
        "predicted_confidence",
        "predicted_explanation",
        "counterfactual",
        "counterfactual_viewed",
        "review_started_at",
        "review_completed_at",
    )