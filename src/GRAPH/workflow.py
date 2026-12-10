from langgraph.graph import StateGraph, START, END

from .state import CropState
from .nodes import (
    prediction_node,
    explanation_node,
    evaluation_node,
    recommendation_node
)


def create_workflow():

    # Create graph
    graph = StateGraph(CropState)

    # Add nodes
    graph.add_node("prediction", prediction_node)
    graph.add_node("explanation", explanation_node)
    graph.add_node("evaluation", evaluation_node)
    graph.add_node("recommendation", recommendation_node)

    # Define workflow
    graph.add_edge(START, "prediction")
    graph.add_edge("prediction", "explanation")
    graph.add_edge("explanation", "evaluation")
    graph.add_edge("evaluation", "recommendation")
    graph.add_edge("recommendation", END)

    # Compile graph
    workflow = graph.compile()

    return workflow 

from src.GRAPH.workflow import create_workflow


# Create the LangGraph workflow
workflow = create_workflow()

# Print the workflow structure
print("\n===== LANGGRAPH WORKFLOW =====\n")

print(workflow.get_graph().draw_ascii())

print("\n==============================\n")