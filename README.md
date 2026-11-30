# GlycoGuide

A small Flask app for the included `best_model.joblib` diabetes estimator. Its interface is inspired by the clean white-and-yellow reference screenshots and includes a questionnaire, a perturbation-based explanation, and general health guidance.

## Run locally

Use Python 3.10 or newer:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

The model file is loaded from the same directory as `app.py`. It was serialized with scikit-learn 1.7.2; use a compatible scikit-learn environment when running the app.

## Deploy on Render

1. Push this project to a GitHub repository, including `best_model.joblib` and `render.yaml`.
2. In Render, choose **New → Blueprint**, connect the repository, and apply the `glycoguide` service from `render.yaml`.
3. Wait for the build and health check to pass, then open the service's `onrender.com` URL.

The Blueprint pins Python 3.12.10 to keep the runtime compatible with the serialized model, installs dependencies from `requirements.txt`, and starts the app with Gunicorn. Render provides the public HTTPS endpoint. The app does not store questionnaire answers, but this is a public service: avoid entering identifying details and don't treat its output as medical advice.

## About the estimate

The app expects the model's 21 named input features and class `1` as its positive class. The displayed score is the model's raw output, not a clinically validated probability. Its explanation changes one input at a time to a fixed reference profile, then reports the difference from the submitted model score. This is a local sensitivity explanation, not a causal explanation or SHAP value; interactions mean the differences do not add up.

Answers are processed in memory for the submitted request and are not written to a database. The result is educational only, not a medical diagnosis or personalized treatment advice. A healthcare professional can recommend appropriate screening, such as an A1C or blood glucose test.
