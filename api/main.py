from fastapi import FastAPI

from api.schemas import CropInput, CropResponse
from src.GRAPH.workflow import create_workflow


app = FastAPI(
    title="CropYield AI API",
    description="Crop Yield Prediction and Decision Support API",
    version="1.0.0"
)


# Create LangGraph workflow
workflow = create_workflow()


@app.get("/")
def home():
    return {
        "message": "CropYield AI API is running"
    }


@app.post("/predict", response_model=CropResponse)
def predict_crop(data: CropInput):

    # Convert Pydantic input into dictionary
    input_data = data.model_dump()

    # Run complete LangGraph workflow
    result = workflow.invoke({
        "input_data": input_data
    })

    # Return final API response
    return {
        "predicted_yield": result["predicted_yield"],
        "yield_category": result["yield_category"],
        "shap_explanation": result["shap_explanation"],
        "recommendation": result["recommendation"]
    }
