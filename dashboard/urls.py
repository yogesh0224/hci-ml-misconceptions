from django.urls import path
from . import views

urlpatterns = [
    path("teacher/inbox/", views.teacher_inbox, name="teacher_inbox"),
    path("teacher/action/<int:submission_id>/", views.set_action, name="set_action"),
    path("teacher/predict/", views.run_predictions, name="run_predictions"),
    path("teacher/summary/", views.teacher_summary, name="teacher_summary"),
    path("teacher/train/", views.train_model_view, name="train_model_view"),
    path("teacher/predict-ml/", views.predict_with_model_view, name="predict_with_model_view"),
    path("teacher/submission/<int:submission_id>/", views.submission_detail, name="submission_detail"),
    path("teacher/study-results/", views.study_results, name="study_results"),


]
