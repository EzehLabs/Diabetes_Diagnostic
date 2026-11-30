import unittest

import numpy as np

from app import FEATURES, build_suggestions, create_app, explain_estimate, parse_form


class FakeModel:
    classes_ = np.array([0, 1])
    feature_importances_ = np.arange(1, len(FEATURES) + 1, dtype=float)
    feature_importances_ /= feature_importances_.sum()

    def predict_proba(self, frame):
        score = frame["BMI"].to_numpy(dtype=float) / 100
        return np.column_stack((1 - score, score))


def valid_form():
    form = {}
    for name in FEATURES:
        if name == "BMI":
            form[name] = "25"
        elif name in ("Age", "Education", "Income", "GenHlth"):
            form[name] = "1"
        elif name in ("MentHlth", "PhysHlth"):
            form[name] = "0"
        else:
            form[name] = "0"
    return form


class AppTests(unittest.TestCase):
    def test_parse_form_rejects_out_of_range_values(self):
        form = valid_form()
        form["BMI"] = "101"

        with self.assertRaisesRegex(ValueError, "BMI"):
            parse_form(form)

    def test_explanation_uses_model_score_and_reports_local_impacts(self):
        values = parse_form(valid_form())
        values["BMI"] = 40
        result = explain_estimate(FakeModel(), values)

        self.assertAlmostEqual(result["score"], 0.4)
        self.assertEqual(len(result["impacts"]), 1)
        self.assertEqual(result["impacts"][0]["name"], "BMI")
        self.assertAlmostEqual(result["impacts"][0]["impact"], 0.15)
        self.assertEqual(len(result["drivers"]), 5)
        self.assertEqual(result["drivers"][0]["name"], "Income")

    def test_estimate_route_renders_result_with_injected_model(self):
        client = create_app(FakeModel()).test_client()

        response = client.post("/estimate", data=valid_form())

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"YOUR MODEL OUTPUT", response.data)
        self.assertIn(b"Most-used features in the model", response.data)
        self.assertIn(b"Gentle next steps", response.data)

    def test_estimate_route_reports_missing_answers(self):
        client = create_app(FakeModel()).test_client()

        response = client.post("/estimate", data={})

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Please answer", response.data)

    def test_suggestions_are_general_and_do_not_recommend_treatment_changes(self):
        values = parse_form(valid_form())

        suggestions = build_suggestions(values)

        self.assertTrue(any("A clinician" in item for item in suggestions))
        self.assertFalse(any("medication" in item.lower() for item in suggestions))


if __name__ == "__main__":
    unittest.main()
