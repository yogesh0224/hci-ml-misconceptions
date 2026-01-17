from django.db import models

class MLConfig(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    uncertainty_threshold = models.FloatField(default=0.55)
    counterfactual = models.JSONField(null=True, blank=True)

    def __str__(self):
        return f"MLConfig(threshold={self.uncertainty_threshold:.2f})"
