from typing import TypedDict, List, Dict


class CropState(TypedDict, total=False):

    # User input
    input_data: Dict

    # ML prediction
    predicted_yield: float

    # SHAP explanation
    shap_explanation: List[Dict]

    # Yield category
    yield_category: str

    # LLM recommendation
    recommendation: str