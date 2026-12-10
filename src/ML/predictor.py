import pandas as pd

from .model_loader import load_model


# Load model once when the application starts
model = load_model()


def predict_yield(input_data: dict) -> float:
    """
    Predict crop yield using the trained Random Forest pipeline.

    Parameters
    ----------
    input_data : dict
        Agricultural input features.

    Returns
    -------
    float
        Predicted crop yield.
    """

    # Convert input dictionary into DataFrame
    input_df = pd.DataFrame([input_data])

    # Make prediction
    prediction = model.predict(input_df)

    # Return single prediction value
    return float(prediction[0])