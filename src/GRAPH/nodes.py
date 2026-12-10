from src.ML.predictor import predict_yield
from src.ML.explainer import explain_prediction
from src.LLM.llm import get_llm
from src.LLM.prompts import get_recommendation_prompt


def prediction_node(state: dict):
    """
    Predict crop yield using the ML model.
    """

    prediction = predict_yield(state["input_data"])

    return {
        "predicted_yield": prediction
    }


def explanation_node(state: dict):
    """
    Generate SHAP explanation for the prediction.
    """

    explanation = explain_prediction(
        state["input_data"],
        top_n=5
    )

    return {
        "shap_explanation": explanation
    }


def evaluation_node(state: dict):
    """
    Classify predicted yield as Low, Medium, or High.
    """

    predicted_yield = state["predicted_yield"]

    if predicted_yield < 1:
        category = "Low"
    elif predicted_yield < 2:
        category = "Medium"
    else:
        category = "High"

    return {
        "yield_category": category
    }


def recommendation_node(state: dict):
    """
    Generate agricultural recommendations using the LLM.
    """

    llm = get_llm()
    prompt = get_recommendation_prompt()

    chain = prompt | llm

    response = chain.invoke({
    "predicted_yield": state["predicted_yield"],
    "yield_category": state["yield_category"],
    "shap_explanation": state["shap_explanation"]
})

    return {
        "recommendation": response.content
    }