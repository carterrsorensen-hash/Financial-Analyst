from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
import tabulate as t

from stock_tools import get_stock, moving_average, risk_assessment

load_dotenv()


class FinanceResponse(BaseModel):
    topic: str
    reasoning: str
    stocks: list[str] = Field(default_factory=list)
    moving_averages: list[dict] = Field(default_factory=list)
    risk: list[dict]= Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)

def print_response(response):
    try:
        answer= response["structured_response"]

        print ("\n" + "="*50 + "\n")

        #title
        print(getattr(answer, "topic", "No topic provided"))
        print("-"*50)

        #reasoning
        print("Reasoning:"+"\n")
        print(getattr(answer, "reasoning", "No reasoning provided"))
        print("\n")

        #stocks
        if getattr(answer, "stocks", []):
            print("Stocks:")
            print(getattr(answer, "stocks"))
            print("\n")
            
        #moving averages
        if getattr(answer, "moving_averages", []):
            print("Moving Average Data:")
            print(t.tabulate(getattr(answer, "moving_averages"), headers="keys", tablefmt="grid"))
            print("\n")
        #risk assessment
        if getattr(answer, "risk", []):
            print("Risk Assessment:")
            print(t.tabulate(getattr(answer, "risk"), headers="keys", tablefmt="grid"))
            print("\n")
        #sources
        if getattr(answer, "sources", []):
            print("Sources:")
            print(getattr(answer, "sources"))
            print("\n")
        #tools
        if getattr(answer, "tools_used", []):
            print("Tools Used:")
            print(getattr(answer, "tools_used"))

        print ("\n" + "="*50 + "\n")
    except Exception as e:
        print(f"Error: {e}")

def main():
    # Switch this to an Anthropic model if you want to use Claude as a base instead & switch library to langchain_anthropic.
    llm = ChatOpenAI(model="gpt-4o-mini")

    agent = create_agent(
        model=llm,
        tools=[get_stock,moving_average, risk_assessment],
        system_prompt=(
            "You are a financial advisor. You will provide direct investment advice based on the user's query Ensure to provide reasoning for your advice. Utilize the get_stock tool to fetch stock data when necessary."
            "If you do not get a specific ticker from the user, respond with general advice based on their query, but respond with specific tickers and analyze their values with get_stock."
            "Ensure that if the user asks for it, you provide moving averages and specific stock data for the stocks you recommend using get_stock and moving_average."
        ),
        response_format=FinanceResponse,
    )
    messages=[]
    while True:
        user_input=input("Please enter your financial query: ")
        print("Response Loading...")
        messages.append({
            "role":"user",
            "content":user_input
        })
        if user_input.lower() in ["exit", "quit", "stop", "cancel"]:
            print("Goodbye!")
            break
        finished_response = agent.invoke({
            "messages": messages
        })
        messages=finished_response["messages"]
        print_response(finished_response)


if __name__ == "__main__":
    main()