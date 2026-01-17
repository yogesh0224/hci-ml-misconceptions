# Human-Centered ML for Identifying Programming Misconceptions

## Overview
This project explores how human-centered machine learning can support teachers
in identifying common programming misconceptions without reducing trust or
instructional control.

The system combines:
- A trainable ML classifier
- Human-in-the-loop correction
- Explainable predictions
- Uncertainty-aware UI
- Counterfactual “what-if” explanations

## System Features
- Teacher dashboard with ML On / ML Off study conditions
- Accept / Correct / Unclear workflow
- Confidence and uncertainty signaling
- Feature-based explanations
- Counterfactual suggestions
- Controlled evaluation with time-to-decision metrics

## Study Results (Pilot)
In a small controlled study (ML On vs ML Off), ML assistance reduced average
teacher review time while preserving human agency.

## Screenshots

### Teacher Inbox (ML On)
![Inbox ML On](screenshots/01_inbox_ml_on.png)

### Teacher Inbox (ML Off)
![Inbox ML Off](screenshots/02_inbox_ml_off.png)

### Confident Prediction with Explanation
![Confident Explanation](screenshots/03_detail_confident_explanation.png)

### Uncertain Prediction with Counterfactual
![Uncertain Counterfactual](screenshots/04_detail_uncertain_counterfactual.png)

### Study Results
![Study Results](screenshots/05_study_results.png)

## Tech Stack
- Django (Python)
- scikit-learn
- HTML / CSS
- SQLite (development)

## Ethics
- No automated grading
- Teachers can always override ML predictions
- Uncertainty and explanations are explicitly surfaced

## Status
Research prototype / pilot system.
