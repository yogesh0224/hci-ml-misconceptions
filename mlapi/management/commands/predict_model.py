from django.core.management.base import BaseCommand
from submissions.models import Submission, MisconceptionLabel
from mlapi.features import featurize

import joblib
import os

MODEL_PATH = "mlapi/model.pkl"

class Command(BaseCommand):
    help = "Run model predictions on all submissions and store predicted_label + confidence."

    def handle(self, *args, **options):
        if not os.path.exists(MODEL_PATH):
            self.stdout.write(self.style.ERROR("Model not found. Run: python manage.py train_model"))
            return

        model = joblib.load(MODEL_PATH)
        labels_by_slug = {l.name: l for l in MisconceptionLabel.objects.all()}

        subs = Submission.objects.all()
        updated = 0

        for s in subs:
            x = featurize(s.code)

            # predict_proba exists for LogisticRegression
            probs = model.predict_proba([x])[0]
            classes = model.classes_
            best_idx = int(probs.argmax())
            best_slug = classes[best_idx]
            conf = float(probs[best_idx])

            s.predicted_label = labels_by_slug.get(best_slug)
            s.predicted_confidence = conf
            s.save()
            updated += 1

        self.stdout.write(self.style.SUCCESS(f"Updated {updated} submissions with model predictions."))
