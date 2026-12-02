"""Generate a prediction only when all required models agree."""

import logging
from model_loader import load_models
from model_disagreement import evaluate_model_disagreement

LOGGER = logging.getLogger(__name__)


def get_random_prediction(df):
    """Return (authorized limit or None, current flow, validation result)."""

    current_flow = None

    try:
        # Select ONE row, not a different random row for each model.
        random_row = df.sample(n=1)
        current_flow = float(random_row["P_difference"].iloc[0])

        predictions = {}

        # Each model receives its own expected feature order, but the
        # underlying operating condition is identical for all models.
        for name, model in load_models().items():
            features = random_row[list(model.feature_names_in_)]
            predictions[name] = float(model.predict(features)[0])

        # Run the safety gate BEFORE returning the primary prediction.
        validation = evaluate_model_disagreement(predictions, current_flow)

        # Log reasons, not raw predictions, to the server log.
        if not validation["accepted"]:
            LOGGER.warning("Prediction blocked: %s", validation["reasons"])
            return None, current_flow, validation

        return predictions["HistGradientBoosting"], current_flow, validation

    except Exception:
        # Fail closed if a model cannot load, a feature is missing,
        # or inference fails. Never fall back to a single model.
        LOGGER.exception("Operator model validation failed")
        return None, current_flow, {
            "accepted": False,
            "reasons": ["Model validation unavailable"],
        }
