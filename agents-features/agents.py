from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq


load_dotenv()


model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

@tool
def get_claim_status(claim_id, str) -> dict:
    """Retrieve the current status of an insurance claim."""
    
    claims = {
        "CLM-1001": {
            "status": "Under Review",
            "estimated_days": 5
        },
        "CLM-1002": {
            "status": "Approved",
            "approved_amount": 2500
        }
    }
    
    return claims.get(claim_id, {"error": "Claim not found"})

# creat the agent

agent = create_agent(
    model=model,
    tools=[get_claim_status],
    system_prompt=(
        "You are an insurance customer support agent. "
        "Use available tools to retrieve claim information. "
        "Never invent claim information. "
        "Ask for the claim ID if it is missing."
    )
)


    
    
result = agent.invoke({
    "messages": [
           {
            "role": "user",
            "content": "What amount was approved for CLM-1002?"
            }
        ] 
})

    
print(result["messages"][-1].content + "\n")
    


