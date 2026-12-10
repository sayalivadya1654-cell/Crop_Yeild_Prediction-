import pandas as pd
import shap

from .model_loader import load_model


model = load_model()


def explain_prediction(input_data: dict, top_n: int = 5) -> list:
    """
    Explain an individual crop-yield prediction using SHAP.

    One-hot encoded categorical features are aggregated back
    to their original feature names.
    """

    # Convert input dictionary to DataFrame
    input_df = pd.DataFrame([input_data])

    # Get preprocessing pipeline and Random Forest model
    preprocessor = model.named_steps["preprocessor"]
    rf_model = model.named_steps["model"]

    # Transform input using the same preprocessing used during training
    transformed_input = preprocessor.transform(input_df)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Create SHAP TreeExplainer
    explainer = shap.TreeExplainer(rf_model)

    # Calculate SHAP values
    #
    # check_additivity=False prevents SHAP from raising an
    # additivity error caused by numerical differences.
    shap_values = explainer.shap_values(
        transformed_input,
        check_additivity=False
    )

    # Get SHAP values for the first input row
    shap_values = shap_values[0]

    # --------------------------------------------
    # Aggregate encoded categorical features
    # --------------------------------------------

    aggregated = {}

    for encoded_feature, shap_value in zip(
        feature_names,
        shap_values
    ):

        shap_value = float(shap_value)

        # Numerical feature
        if encoded_feature.startswith("num__"):

            original_feature = encoded_feature.replace(
                "num__",
                ""
            )

        # Categorical feature
        elif encoded_feature.startswith("cat__"):

            categorical_feature = encoded_feature.replace(
                "cat__",
                ""
            )

            if categorical_feature.startswith("Crop_"):

                original_feature = "Crop"

            elif categorical_feature.startswith("Season_"):

                original_feature = "Season"

            elif categorical_feature.startswith("State_"):

                original_feature = "State"

            else:

                original_feature = categorical_feature

        else:

            original_feature = encoded_feature

        # Add SHAP contribution
        aggregated[original_feature] = (
            aggregated.get(original_feature, 0.0)
            + shap_value
        )

    # --------------------------------------------
    # Create explanation list
    # --------------------------------------------

    explanation = []

    for feature, shap_value in aggregated.items():

        explanation.append(
            {
                "feature": feature,
                "value": input_data.get(feature),
                "shap_value": round(shap_value, 4),
                "impact": round(abs(shap_value), 4)
            }
        )

    # Sort by absolute SHAP impact
    explanation.sort(
        key=lambda x: x["impact"],
        reverse=True
    )

    # Return top features
    return explanation[:top_n]
