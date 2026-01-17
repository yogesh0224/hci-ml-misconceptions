from django.db import models

class MisconceptionLabel(models.Model):
    """
    Conceptual misconception categories (not syntax errors).
    """
    name = models.SlugField(unique=True)  # e.g., off_by_one
    title = models.CharField(max_length=120)  # e.g., Off-by-one error
    description = models.TextField()  # teacher-facing explanation
    student_explanation = models.TextField(blank=True)  # student-facing explanation
    example_fix = models.TextField(blank=True)  # optional example corrected code

    def __str__(self) -> str:
        return self.title


class Submission(models.Model):
    """
    A single student code submission + ML prediction + teacher feedback.
    """
    code = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    is_uncertain = models.BooleanField(default=False)
    counterfactual_viewed = models.BooleanField(default=False)
    counterfactual = models.JSONField(null=True, blank=True)


    # ML output
    predicted_label = models.ForeignKey(
        MisconceptionLabel,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="predicted_submissions",
    )
    predicted_confidence = models.FloatField(null=True, blank=True)
    predicted_explanation = models.JSONField(null=True, blank=True)

    # Human-in-the-loop: teacher can confirm/correct
    ACTION_CHOICES = [
        ("accepted", "Accepted prediction"),
        ("corrected", "Corrected label"),
        ("unclear", "Marked unclear"),
        ("unreviewed", "Unreviewed"),
    ]
    teacher_action = models.CharField(
        max_length=20, choices=ACTION_CHOICES, default="unreviewed"
    )

    true_label = models.ForeignKey(
        MisconceptionLabel,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="true_submissions",
        help_text="Teacher-corrected or ground-truth label",
    )

    teacher_note = models.TextField(blank=True)
    # Study mode fields (for evaluation)
    STUDY_CHOICES = [
        ("ml_on", "ML On"),
        ("ml_off", "ML Off"),
    ]
    study_condition = models.CharField(
        max_length=10, choices=STUDY_CHOICES, default="ml_on"
    )

    review_started_at = models.DateTimeField(null=True, blank=True)
    review_completed_at = models.DateTimeField(null=True, blank=True)

    def __str__(self) -> str:
        return f"Submission #{self.id} ({self.teacher_action})"
