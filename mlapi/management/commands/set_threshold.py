import numpy as np
from django.core.management.base import BaseCommand
from submissions.models import Submission
from mlapi.model_utils import load_model, predict_one
from mlapi.models import MLConfig

class Command(BaseCommand):
    help = "Set uncertainty threshold based on confidence distribution on labeled submissions."

    def add_arguments(self, parser):
        parser.add_argument("--quantile", type=float, default=0.35, help="Quantile for uncertainty cutoff (0-1).")

    def handle(self, *args, **options):
        q = options["quantile"]
        model = load_model()
        if model is None:
            self.stdout.write(self.style.ERROR("No model found. Train first."))
            return

        labeled = Submission.objects.exclude(true_label=None)
        if labeled.count() < 10:
            self.stdout.write(self.style.ERROR("Need >=10 labeled samples to set threshold."))
            return

        confs = []
        for s in labeled:
            slug, conf, expl = predict_one(model, s.code)
            confs.append(conf)

        confs = np.array(confs)
        thr = float(np.quantile(confs, q))

        cfg, _ = MLConfig.objects.get_or_create(id=1)
        cfg.uncertainty_threshold = thr
        cfg.save()

        self.stdout.write(self.style.SUCCESS(
            f"Set uncertainty_threshold to {thr:.3f} using quantile {q} from {len(confs)} labeled samples."
        ))
