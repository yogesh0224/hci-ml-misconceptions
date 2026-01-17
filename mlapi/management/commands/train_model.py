from django.core.management.base import BaseCommand
from submissions.models import Submission
from mlapi.features import featurize

import joblib
import os

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_PATH = "mlapi/model.pkl"

class Command(BaseCommand):
    help = "Train a scikit-learn model using teacher-labeled submissions (true_label)."

    def handle(self, *args, **options):
        labeled = Submission.objects.exclude(true_label=None)

        if labeled.count() < 10:
            self.stdout.write(self.style.ERROR(
                f"Not enough labeled data to train. Need ~10+, have {labeled.count()}."
            ))
            return

        X = [featurize(s.code) for s in labeled]
        y = [s.true_label.name for s in labeled]  # use slug as class label

        pipe = Pipeline([
            ("vec", DictVectorizer(sparse=True)),
            ("clf", LogisticRegression(max_iter=1000)),
        ])

        pipe.fit(X, y)

        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(pipe, MODEL_PATH)

        self.stdout.write(self.style.SUCCESS(
            f"Trained model on {labeled.count()} labeled submissions. Saved to {MODEL_PATH}"
        ))
