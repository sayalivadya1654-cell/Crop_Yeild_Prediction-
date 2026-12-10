from langchain_core.prompts import ChatPromptTemplate


def get_recommendation_prompt():

    prompt = ChatPromptTemplate.from_template(
        """
You are an agricultural AI assistant.

You are given:
1. A machine learning crop-yield prediction.
2. The yield category.
3. SHAP-based feature contributions.

Predicted Yield:
{predicted_yield}

Yield Category:
{yield_category}

SHAP Explanation:
{shap_explanation}

Your task is to explain the prediction and provide practical
general recommendations.

Follow this format:

Yield Assessment:
- State the predicted yield and yield category.
- Do not compare it with external crop-yield statistics.

Key Factors:
- Explain the most important SHAP features.
- Mention the actual feature values.
- Positive SHAP value means the feature pushed this prediction
  higher relative to the model baseline.
- Negative SHAP value means the feature pushed this prediction
  lower relative to the model baseline.
- Do NOT interpret SHAP as causation.
- Do NOT say that increasing or decreasing a feature will
  definitely increase or decrease crop yield.
- Use phrases such as "had a negative contribution to this
  prediction" instead of "reduced yield."

Recommendations:
- Give 3 practical and general agricultural recommendations.
- Recommendations should be related to the important features.
- Clearly label recommendations as general agricultural guidance.
- Do NOT invent exact fertilizer quantities, percentages,
  optimal temperature ranges, yield benchmarks, or other
  numerical agricultural facts unless they are provided.
- Do NOT claim that changing a feature will definitely improve
  the model prediction.

Important:
- Use only the information provided.
- Do not invent input values.
- Do not interpret encoded categories as different crops
  or locations.
- Do not infer causality from SHAP values.
- Keep the response concise and easy to understand.
"""
    )

    return prompt