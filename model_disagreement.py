"""Shared model disagreement rules for the capstone prototype."""

import numpy as np

# These are experimental settings, NOT approved operating limits.
RELATIVE_THRESHOLD = 5.0
ABSOLUTE_THRESHOLD = 250.0
REQUIRED_MODELS = ("HistGradientBoosting", "KNN", "SVR_RBF")


def operating_status(percent):
    """Match the existing Operator View's status boundaries exactly."""
    if percent > 95:
        return "Critical"
    if percent > 85:
        return "Caution"
    return "Normal"


def evaluate_model_disagreement(
    predictions,
    current_flow,
    relative_threshold=RELATIVE_THRESHOLD,
    absolute_threshold=ABSOLUTE_THRESHOLD,
    block_status_disagreement=True,
):
    """Return an acceptance decision and diagnostic measurements.

    This function deliberately does not depend on Streamlit. Both views
    can use the same rules, and tests can exercise them without a GUI.
    A failed or missing model must never be silently ignored.
    """

    # Start with a rejection. Only valid, agreeing outputs can pass.
    result = {
        "accepted": False,
        "absolute_disagreement": np.nan,
        "relative_disagreement": np.nan,
        "boundary_disagreement": False,
        "status_disagreement": False,
        "reasons": [],
    }

    # Check model identity as well as the number of predictions.
    try:
        if set(predictions) != set(REQUIRED_MODELS):
            raise ValueError("Missing or unexpected model")

        values = np.asarray(
            [predictions[name] for name in REQUIRED_MODELS], dtype=float
        )
        current_flow = float(current_flow)
        thresholds = np.asarray(
            [relative_threshold, absolute_threshold], dtype=float
        )

        # This prototype assumes positive limits and nonnegative flow.
        # A signed-flow application needs a separately validated rule.
        if (values.shape != (3,) or not np.isfinite(values).all()
                or (values <= 0).any() or not np.isfinite(current_flow)
                or current_flow < 0 or not np.isfinite(thresholds).all()
                or (thresholds < 0).any()):
            raise ValueError("Invalid input")

    except (TypeError, ValueError, OverflowError):
        result["reasons"] = ["Invalid model output, flow, or threshold"]
        return result

    # Compare the most optimistic and most conservative predictions.
    minimum = float(values.min())
    maximum = float(values.max())
    spread = maximum - minimum
    relative = 100 * (spread / float(np.median(values)))

    # A limit equal to current flow counts as reaching the boundary.
    boundary = minimum <= current_flow < maximum

    # Even a small numerical difference can change the dashboard status.
    statuses = [operating_status(100 * current_flow / v) for v in values]
    status_conflict = len(set(statuses)) > 1

    reasons = []
    if not np.isfinite(relative) or relative > relative_threshold:
        reasons.append("Excessive relative disagreement")
    if spread > absolute_threshold:
        reasons.append("Excessive MW disagreement")
    if boundary:
        reasons.append("Stability boundary disagreement")
    if block_status_disagreement and status_conflict:
        reasons.append("Operating status disagreement")

    # Passing means agreement only, not proof of physical stability.
    result.update(
        accepted=not reasons,
        absolute_disagreement=spread,
        relative_disagreement=relative,
        boundary_disagreement=boundary,
        status_disagreement=status_conflict,
        reasons=reasons,
    )
    return result
