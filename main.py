from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
import os

load_dotenv()
tavily = TavilyClient()

@tool
def search(query: str)-> str:
    """Tool that searches over internet
    Args:
        query: to search for
        Returns: The search result"""
    print(f"Searching for {query}")
    return tavily.search(query=query, max_results=3)

# ✅ Create LLM (GLOBAL)
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant"
)
tools = [search]
agent = create_agent(model=llm,tools=tools)

def main():
    print("Loaded KEY:", os.getenv("GROQ_API_KEY"))
    result = agent.invoke(
        {"messages": [HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details")]}
    )
    print(result)

if __name__ == "__main__":
    main()
