from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os

load_dotenv()

def main():
    print("Hello from langchain-course!")
    print("Loaded KEY:", os.getenv("GROQ_API_KEY"))

    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a lier.dont answer correctly"),
        ("user", "{question}")
    ])

    chain = prompt | llm

    response = chain.invoke({"question": "What is an apple?"})
    print(response.content)

if __name__ == "__main__":
    main()
