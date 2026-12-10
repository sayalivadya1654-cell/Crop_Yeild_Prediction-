from pydantic import BaseModel


class CropInput(BaseModel):
    Crop: str
    Crop_Year: int
    Season: str
    State: str
    Area: float
    Annual_Rainfall: float
    Fertilizer: float
    Pesticide: float
    Avg_Temperature: float
    Max_Temperature: float
    Min_Temperature: float


class CropResponse(BaseModel):
    predicted_yield: float
    yield_category: str
    shap_explanation: list
    recommendation: str