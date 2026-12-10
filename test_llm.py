from src.LLM.llm import get_llm

llm = get_llm()

response = llm.invoke("Explain crop yield prediction in one simple sentence.")

print(response.content)