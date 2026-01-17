import random
from django.core.management.base import BaseCommand
from submissions.models import Submission

class Command(BaseCommand):
    help = "Randomly assigns submissions to ML On vs ML Off for study mode."

    def handle(self, *args, **options):
        subs = list(Submission.objects.all())
        random.shuffle(subs)

        for i, s in enumerate(subs):
            s.study_condition = "ml_on" if i % 2 == 0 else "ml_off"
            s.save()

        self.stdout.write(self.style.SUCCESS(f"Assigned study conditions for {len(subs)} submissions."))
