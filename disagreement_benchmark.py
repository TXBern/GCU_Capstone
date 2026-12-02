"""Research-only threshold calibration using labeled validation rows."""

import numpy as np
import pandas as pd
from model_loader import load_models
from model_disagreement import evaluate_model_disagreement, ABSOLUTE_THRESHOLD


def benchmark_model_disagreement(
    df,
    target_column="P_diff_target0_est",
    sample_size=1000,
    thresholds=(2.5, 5, 10, 15, 20, 100),
    absolute_threshold=ABSOLUTE_THRESHOLD,
):
    """Return per-row diagnostics and a threshold comparison table.

    Supply held-out simulation cases for actual calibration. The bundled
    CSV is suitable for exploratory testing only until provenance is known.
    Never substitute the estimated/predicted target for actual labels.
    """

    # Keep only rows with finite, positive reference limits and valid flow.
    actual = pd.to_numeric(df[target_column], errors="coerce")
    flow = pd.to_numeric(df["P_difference"], errors="coerce")
    valid = np.isfinite(actual) & (actual > 0) & np.isfinite(flow) & (flow >= 0)
    sample = df.loc[valid].copy()
    if sample.empty or sample_size <= 0:
        raise ValueError("No usable labeled validation rows")
    sample = sample.sample(n=min(sample_size, len(sample)), random_state=42)

    # Run each model once per row. Reuse predictions for every cutoff.
    # A failed inference is retained as NaN so it counts as a rejection.
    rows = []
    models = load_models()
    for _, row in sample.iterrows():
        predictions = {}
        for name, model in models.items():
            try:
                features = row.to_frame().T[list(model.feature_names_in_)]
                predictions[name] = float(model.predict(features)[0])
            except Exception:
                predictions[name] = np.nan

        actual_limit = float(row[target_column])
        current_flow = float(row["P_difference"])
        primary = predictions["HistGradientBoosting"]
        result = evaluate_model_disagreement(predictions, current_flow)

        # False-safe means the primary predicts remaining margin when
        # the reference limit has already been reached or exceeded.
        rows.append({
            "sample_id": row.get("sample_id"),
            "Actual limit (MW)": actual_limit,
            "Current flow (MW)": current_flow,
            **predictions,
            "Error (MW)": primary - actual_limit,
            "False safe": bool(current_flow < primary and current_flow >= actual_limit),
            "Spread (MW)": result["absolute_disagreement"],
            "Spread (%)": result["relative_disagreement"],
            "Boundary conflict": result["boundary_disagreement"],
            "Status conflict": result["status_disagreement"],
        })

    details = pd.DataFrame(rows)
    summaries = []

    # Sweep the relative cutoff while keeping all other rules fixed.
    # Include an ungated baseline for comparison (not for deployment).
    for cutoff in (None, *thresholds):
        if cutoff is None:
            accepted = np.isfinite(details["HistGradientBoosting"]) & (details["HistGradientBoosting"] > 0)
        else:
            accepted = (
                (details["Spread (%)"] <= cutoff)
                & (details["Spread (MW)"] <= absolute_threshold)
                & ~details["Boundary conflict"]
                & ~details["Status conflict"]
            )
        selected = details.loc[accepted]
        unsafe = int(selected["False safe"].sum())
        count = len(selected)

        # Undefined rates stay NaN when no predictions are accepted.
        summaries.append({
            "Relative cutoff (%)": "Ungated" if cutoff is None else str(cutoff),
            "Accepted": count,
            "Rejected": len(details) - count,
            "Coverage (%)": 100 * count / len(details),
            "Accepted RMSE (MW)": np.sqrt(np.mean(selected["Error (MW)"] ** 2)) if count else np.nan,
            "False-safe count": unsafe,
            "False-safe rate (%)": 100 * unsafe / count if count else np.nan,
        })

    return details, pd.DataFrame(summaries)
