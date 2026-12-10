from src.GRAPH.workflow import create_workflow


# Create the LangGraph workflow
workflow = create_workflow()

# Print the workflow structure
print("\n===== LANGGRAPH WORKFLOW =====\n")

print(workflow.get_graph().draw_ascii())

print("\n==============================\n")