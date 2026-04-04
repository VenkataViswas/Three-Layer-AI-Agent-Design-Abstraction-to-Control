from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage


# --- Tools (LangChain @tool decorator) ---


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a product in the catalog."""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)



llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

tools = [get_product_price,apply_discount]
agent = create_agent(model=llm, tools=tools)

system_prompt = SystemMessage(
    content=(
        "You are a strict shopping assistant.\n\n"
        "RULES:\n"
        "1. ALWAYS call get_product_price first.\n"
        "2. THEN call apply_discount.\n"
        "3. NEVER calculate manually.\n"
        "4. DO NOT ask questions. Just act.\n"
    )
)



def main():
    print("Hello!")
    response = agent.invoke(
        {  
            "messages":[system_prompt, HumanMessage(
                content="What is the price of a laptop with a gold discount?"
            )]
        }
    )
    print("\n--------- RESPONSE ----------\n")
    print(response)

if __name__ == "__main__":
    main()