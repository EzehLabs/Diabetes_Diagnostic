from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request


MODEL_PATH = Path(__file__).with_name("best_model.joblib")

FEATURE_GROUPS = [
    {
        "title": "Health history",
        "description": "A few health-history questions used by the model.",
        "fields": [
            {
                "name": "HighBP",
                "label": "Have you ever been told you have high blood pressure?",
                "kind": "binary",
                "reference": 0,
            },
            {
                "name": "HighChol",
                "label": "Have you ever been told you have high cholesterol?",
                "kind": "binary",
                "reference": 0,
            },
            {
                "name": "CholCheck",
                "label": "Have you had a cholesterol check in the past 5 years?",
                "kind": "binary",
                "reference": 1,
            },
            {
                "name": "Smoker",
                "label": "Have you smoked at least 100 cigarettes in your lifetime?",
                "kind": "binary",
                "reference": 0,
            },
            {
                "name": "Stroke",
                "label": "Have you ever been told you had a stroke?",
                "kind": "binary",
                "reference": 0,
            },
            {
                "name": "HeartDiseaseorAttack",
                "label": "Have you ever been told you have heart disease or had a heart attack?",
                "kind": "binary",
                "reference": 0,
            },
            {
                "name": "DiffWalk",
                "label": "Do you have serious difficulty walking or climbing stairs?",
                "kind": "binary",
                "reference": 0,
            },
        ],
    },
    {
        "title": "Everyday wellbeing",
        "description": "Your answers are used only to calculate this estimate.",
        "fields": [
            {
                "name": "BMI",
                "label": "Body mass index (BMI)",
                "kind": "number",
                "min": 10,
                "max": 100,
                "step": 1,
                "hint": "If you do not know it, use a recent estimate or ask a clinician.",
                "reference": 25,
            },
            {
                "name": "PhysActivity",
                "label": "Apart from your regular job, do you do physical activity?",
                "kind": "binary",
                "reference": 1,
            },
            {
                "name": "Fruits",
                "label": "Do you eat fruit one or more times per day?",
                "kind": "binary",
                "reference": 1,
            },
            {
                "name": "Veggies",
                "label": "Do you eat vegetables one or more times per day?",
                "kind": "binary",
                "reference": 1,
            },
            {
                "name": "HvyAlcoholConsump",
                "label": "Does your alcohol use meet the survey's heavy-use definition?",
                "kind": "binary",
                "hint": "The original survey defines this as 14+ drinks per week for men or 7+ for women.",
                "reference": 0,
            },
            {
                "name": "GenHlth",
                "label": "In general, how would you rate your health?",
                "kind": "select",
                "options": [
                    (1, "Excellent"),
                    (2, "Very good"),
                    (3, "Good"),
                    (4, "Fair"),
                    (5, "Poor"),
                ],
                "reference": 2,
            },
            {
                "name": "MentHlth",
                "label": "For how many of the past 30 days was your mental health not good?",
                "kind": "number",
                "min": 0,
                "max": 30,
                "step": 1,
                "reference": 0,
            },
            {
                "name": "PhysHlth",
                "label": "For how many of the past 30 days was your physical health not good?",
                "kind": "number",
                "min": 0,
                "max": 30,
                "step": 1,
                "reference": 0,
            },
        ],
    },
    {
        "title": "Access and background",
        "description": "These are broad survey categories, not a complete picture of you.",
        "fields": [
            {
                "name": "AnyHealthcare",
                "label": "Do you have any kind of health care coverage?",
                "kind": "binary",
                "reference": 1,
            },
            {
                "name": "NoDocbcCost",
                "label": "Was there a time in the past 12 months you needed a doctor but could not see one because of cost?",
                "kind": "binary",
                "reference": 0,
            },
            {
                "name": "Sex",
                "label": "Sex category used by the original survey",
                "kind": "select",
                "options": [(0, "Female"), (1, "Male")],
                "reference": 0,
                "hint": "The model only accepts the two categories in its source survey.",
            },
            {
                "name": "Age",
                "label": "Age group",
                "kind": "select",
                "options": [
                    (1, "18–24"),
                    (2, "25–29"),
                    (3, "30–34"),
                    (4, "35–39"),
                    (5, "40–44"),
                    (6, "45–49"),
                    (7, "50–54"),
                    (8, "55–59"),
                    (9, "60–64"),
                    (10, "65–69"),
                    (11, "70–74"),
                    (12, "75–79"),
                    (13, "80+"),
                ],
                "reference": 8,
            },
            {
                "name": "Education",
                "label": "Highest education level completed",
                "kind": "select",
                "options": [
                    (1, "Never attended / kindergarten only"),
                    (2, "Grades 1–8"),
                    (3, "Grades 9–11"),
                    (4, "High school graduate"),
                    (5, "Some college / technical school"),
                    (6, "College graduate"),
                ],
                "reference": 5,
            },
            {
                "name": "Income",
                "label": "Annual household income category",
                "kind": "select",
                "options": [
                    (1, "Under $10,000"),
                    (2, "$10,000–$14,999"),
                    (3, "$15,000–$19,999"),
                    (4, "$20,000–$24,999"),
                    (5, "$25,000–$34,999"),
                    (6, "$35,000–$49,999"),
                    (7, "$50,000–$74,999"),
                    (8, "$75,000 or more"),
                ],
                "reference": 6,
            },
        ],
    },
]

FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]
FEATURES_BY_NAME = {
    field["name"]: field for group in FEATURE_GROUPS for field in group["fields"]
}


def create_app(model: Any = None) -> Flask:
    app = Flask(__name__)
    app.config["MODEL"] = model

    @app.get("/")
    def index():
        return render_template("index.html", groups=FEATURE_GROUPS)

    @app.post("/estimate")
    def estimate():
        try:
            values = parse_form(request.form)
        except ValueError as error:
            return (
                render_template(
                    "index.html",
                    groups=FEATURE_GROUPS,
                    error=str(error),
                    form_values=request.form,
                ),
                400,
            )

        model_to_use = app.config["MODEL"]
        if model_to_use is None:
            model_to_use = load_model()
        result = explain_estimate(model_to_use, values)
        suggestions = build_suggestions(values)
        return render_template(
            "index.html",
            groups=FEATURE_GROUPS,
            form_values=request.form,
            result=result,
            suggestions=suggestions,
        )

    return app


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Expected the model file at {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    model_features = list(getattr(model, "feature_names_in_", []))
    if model_features != FEATURES:
        raise ValueError(
            "The model's feature names do not match the form fields. "
            f"Expected {FEATURES}, received {model_features}."
        )
    return model


def parse_form(form):
    values = {}
    for name in FEATURES:
        field = FEATURES_BY_NAME[name]
        raw_value = form.get(name, "").strip()
        if not raw_value:
            raise ValueError(f"Please answer: {field['label']}")

        try:
            if field["kind"] == "number":
                value = int(raw_value)
                if not field["min"] <= value <= field["max"]:
                    raise ValueError
            else:
                allowed_values = (
                    {0, 1}
                    if field["kind"] == "binary"
                    else {option[0] for option in field["options"]}
                )
                value = int(raw_value)
                if value not in allowed_values:
                    raise ValueError
        except ValueError:
            raise ValueError(f"Please enter a valid answer for: {field['label']}") from None

        values[name] = value
    return values


def explain_estimate(model, values):
    baseline = {
        name: FEATURES_BY_NAME[name]["reference"] for name in FEATURES
    }
    rows = [values.copy()]
    for name in FEATURES:
        counterfactual = values.copy()
        counterfactual[name] = baseline[name]
        rows.append(counterfactual)

    frame = pd.DataFrame(rows, columns=FEATURES)
    probabilities = model.predict_proba(frame)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The model does not expose a positive class labelled 1.")

    positive_index = classes.index(1)
    scores = probabilities[:, positive_index]
    feature_impacts = [
        {
            "name": name,
            "label": FEATURES_BY_NAME[name]["label"],
            "impact": float(scores[0] - scores[index + 1]),
        }
        for index, name in enumerate(FEATURES)
        if abs(float(scores[0] - scores[index + 1])) >= 0.0005
    ]
    feature_impacts.sort(key=lambda item: abs(item["impact"]), reverse=True)

    importances = np.asarray(model.feature_importances_, dtype=float)
    if importances.shape != (len(FEATURES),):
        raise ValueError("The model's feature importance values do not match its inputs.")
    model_drivers = [
        {
            "name": name,
            "label": FEATURES_BY_NAME[name]["label"],
            "importance": float(importances[index]),
        }
        for index, name in enumerate(FEATURES)
    ]
    model_drivers.sort(key=lambda item: item["importance"], reverse=True)

    return {
        "score": float(scores[0]),
        "impacts": feature_impacts[:5],
        "drivers": model_drivers[:5],
    }


def build_suggestions(values):
    suggestions = [
        "Use this result as a prompt for a conversation, not as a diagnosis. A clinician can assess your personal history and, when appropriate, arrange a blood glucose or A1C test.",
        "Keep up with routine preventive care. A lower model estimate cannot rule out diabetes or replace recommended screening.",
    ]
    if values["HighBP"] or values["HighChol"]:
        suggestions.append(
            "Since you reported high blood pressure or cholesterol, ask your care team how often to check these and what goals are right for you."
        )
    if values["BMI"] >= 30:
        suggestions.append(
            "If weight is a concern for you, a clinician or registered dietitian can help set realistic, supportive goals without crash diets."
        )
    if not values["PhysActivity"]:
        suggestions.append(
            "If it is safe for you, consider building in gentle movement that fits your abilities; a clinician can help adapt activity to your health."
        )
    if not values["Fruits"] or not values["Veggies"]:
        suggestions.append(
            "When practical, adding fruit or vegetables to meals can support general wellbeing. Choose affordable options that work for you."
        )
    if values["NoDocbcCost"]:
        suggestions.append(
            "If cost is a barrier, ask about community health centers, sliding-scale clinics, or local screening programs."
        )
    return suggestions


app = create_app()


if __name__ == "__main__":
    app.run(debug=False)
