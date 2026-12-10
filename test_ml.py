from src.ML.predictor import predict_yield
from src.ML.explainer import explain_prediction


input_data = {
    "Crop": "Wheat",
    "Crop_Year": 2023,
    "Season": "Kharif",
    "State": "Maharashtra",
    "Area": 112,
    "Annual_Rainfall": 1020,
    "Fertilizer": 760,
    "Pesticide": 110,
    "Avg_Temperature": 25.1,
    "Max_Temperature": 42.63,
    "Min_Temperature": 30
}


# Prediction
prediction = predict_yield(input_data)

print("Predicted Yield:", prediction)


# SHAP explanation
explanation = explain_prediction(input_data)

print("\nTop Important Features:")

for item in explanation:
    print(
        item["feature"],
        "→ SHAP:",
        item["shap_value"]
    )