import joblib
from pathlib import Path


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Path to trained model
MODEL_PATH = BASE_DIR / "Models" / "random_forest_pipeline.pkl"


def load_model():
    """
    Load the trained Random Forest pipeline.
    """
    model = joblib.load(MODEL_PATH)
    return model