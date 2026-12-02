"""Load the existing saved models once per Python process."""

from functools import lru_cache
from pathlib import Path
import joblib
from model_disagreement import REQUIRED_MODELS

MODEL_DIR = Path(__file__).resolve().parent / "saved_models"


@lru_cache(maxsize=1)
def load_models():
    # Only load trusted local joblib files. Joblib can execute code.
    # Restart Streamlit after replacing any saved model.
    return {
        name: joblib.load(MODEL_DIR / f"{name}.joblib")
        for name in REQUIRED_MODELS
    }
