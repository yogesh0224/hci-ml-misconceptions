# mlapi/model_utils.py

import os
import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from submissions.models import Submission
from mlapi.features import featurize
from mlapi.explain import top_feature_contributions, label_rationale

MODEL_PATH = "mlapi/model.pkl"


def train_model_from_db(min_samples: int = 10) -> str:
    """
    Train a scikit-learn Logistic Regression model on teacher-labeled submissions.
    Uses MisconceptionLabel.name (slug) as the class label.
    """
    labeled = Submission.objects.exclude(true_label=None)
    n = labeled.count()
    if n < min_samples:
        return f"Not enough labeled data. Need {min_samples}+, have {n}."

    X = [featurize(s.code) for s in labeled]
    y = [s.true_label.name for s in labeled]

    pipe = Pipeline([
        ("vec", DictVectorizer(sparse=True)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(X, y)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    return f"Trained model on {n} labeled submissions. Saved to {MODEL_PATH}."


def load_model():
    """
    Load the trained model pipeline from disk, or return None if missing.
    """
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


def predict_one(model, code: str):
    """
    Predict a single submission.

    Returns:
      (pred_slug, confidence, explanation_list)

    explanation_list is a JSON-serializable list of dicts suitable for storing
    in Submission.predicted_explanation (JSONField).
    """
    x = featurize(code)

    probs = model.predict_proba([x])[0]
    classes = model.classes_

    best_idx = int(probs.argmax())
    pred_slug = classes[best_idx]
    conf = float(probs[best_idx])

    # Explainability (feature contributions filtered in mlapi.explain.py)
    explanation = top_feature_contributions(model, x, pred_slug, k=3)

    # Add a high-level, label-specific rationale at the top (human-centered)
    explanation.insert(0, {
        "feature": "_rationale",
        "human": label_rationale(pred_slug),
        "value": None,
        "contribution": None,
    })

    return pred_slug, conf, explanation
