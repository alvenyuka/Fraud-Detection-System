"""Save the trained model as plain JSON for the live demo.

XGBoost, scikit-learn and scipy are too big for a Vercel function, so api/score.py rebuilds the score
from this file in plain Python. tests/test_export_parity.py checks that both give the same answer.

    python src/export_model_json.py
"""
import json
from pathlib import Path

import joblib

ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "model" / "xgb_fraud_model.pkl"
OUT_PATH = ROOT / "model" / "model_export.json"
TMP_XGB_JSON = ROOT / "model" / "_tmp_xgb_export.json"


def export() -> None:
    """Export the shipped model's trees, isotonic calibration and threshold to model/model_export.json.

    The JSON is what the web demo's pure-Python scorer (api/score.py) evaluates,
    so the demo needs neither XGBoost nor scikit-learn.
    """
    artifact = joblib.load(MODEL_PATH)
    calibrated = artifact["model"]
    first_fold = calibrated.calibrated_classifiers_[0]
    raw_xgb = first_fold.estimator.estimator  # unwrap FrozenEstimator
    booster = raw_xgb.get_booster()

    # Native format keeps full float32 precision (unlike get_dump's text format).
    booster.save_model(str(TMP_XGB_JSON))
    xgb_model = json.loads(TMP_XGB_JSON.read_text())
    learner = xgb_model["learner"]

    base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
    feature_names = learner["feature_names"]
    trees = learner["gradient_booster"]["model"]["trees"]

    # Keep only the fields the pure-Python traversal actually needs.
    compact_trees = []
    for tree in trees:
        compact_trees.append({
            "left": tree["left_children"],
            "right": tree["right_children"],
            "feat": tree["split_indices"],
            "cond": tree["split_conditions"],
            "default_left": tree["default_left"],
        })

    iso = first_fold.calibrators[0]

    export_data = {
        "feature_names": feature_names,
        "base_score": base_score,
        "trees": compact_trees,
        "isotonic_x": iso.X_thresholds_.tolist(),
        "isotonic_y": iso.y_thresholds_.tolist(),
        "operating_threshold": artifact["operating_threshold"],
        # Provenance only; api/score.py does not read these.
        "trained_on": artifact.get("trained_on"),
        "versions": artifact.get("versions"),
    }

    OUT_PATH.write_text(json.dumps(export_data))
    TMP_XGB_JSON.unlink()

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"Exported {len(compact_trees)} trees -> {OUT_PATH} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    export()
