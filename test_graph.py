from src.GRAPH.workflow import create_workflow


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


workflow = create_workflow()


result = workflow.invoke({
    "input_data": input_data
})


print("\nPredicted Yield:")
print(result["predicted_yield"])


print("\nYield Category:")
print(result["yield_category"])


print("\nSHAP Explanation:")
for item in result["shap_explanation"]:
    print(
        item["feature"],
        "→ SHAP:",
        item["shap_value"]
    )


print("\nLLM Recommendation:")
print(result["recommendation"])