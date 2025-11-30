from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
from langchain_tavily import TavilySearch
import os

load_dotenv()
tavily = TavilyClient()

class Source(BaseModel):
    """schema for source used by agent"""
    url: str = Field(description="The url of the source")

class AgentResponse(BaseModel):
    """schema for agent response with answer and sources"""
    answer: str = Field(description="The agent's answer to the question")
    source: List[Source] = Field(default_factory=list, description="The source used to answer the question")

# @tool
# def search(query: str)-> str:
#     """Tool that searches over internet
#     Args:
#         query: to search for
#         Returns: The search result"""
#     print(f"Searching for {query}")
#     return tavily.search(query=query, max_results=2)

# ✅ Create LLM (GLOBAL)
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant"
)
# tools = [search]
tools = [TavilySearch(name="search")]

system_prompt = """
You are an AI agent.  
Use ONLY the tools provided.  
Never call brave_search.  
Always call the 'search' tool for any internet lookup.  
"""
agent = create_agent(model=llm,tools=tools,system_prompt=system_prompt, response_format=AgentResponse)

def main():
    print("Loaded KEY:", os.getenv("GROQ_API_KEY"))
    result = agent.invoke(
        {"messages": [HumanMessage(content="search for 3 job postings for an ai engineer using langchain in india and uae on linkedin and list their details")]}
    )
    print(result)

if __name__ == "__main__":
    main()
