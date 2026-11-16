import os
import logging

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, field_validator
from fastapi import FastAPI, HTTPException

load_dotenv()


MODEL_NAME = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")


if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY is missing")


logger = logging.getLogger(__name__)


# Initializing Model using provider specific class 
model = ChatGroq(
    model=MODEL_NAME,
    max_tokens=400,
    max_retries=1,
    timeout=300
)


# Creating Prompts
prompts = ChatPromptTemplate.from_messages([
    (
        "system",
            """
            You are an engineering support assistant.

            Your responsibilities:
            - Explain Python, APIs, cloud, and AI concepts.
            - Give clear, technically accurate answers.
            - Provide code examples when helpful.
            - Admit uncertainty when you don't know.

            You do not have access to private company
            systems or documents. Never claim otherwise.
            """,
    ),
    ("human", "{question}")
])

# compose the langchain pipeline
chat_chain = prompts | model


# Pydantic class for Request Validation
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    
    @field_validator("message")
    @classmethod
    def validate_message(cls, value:str) -> str:
        value = value.strip()
        
        if not value:
            raise ValueError("Message cannot be empty")
        
        return value


# Model for responding to Request
class ChatResponse(BaseModel):
    reply: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


app = FastAPI(
    title="Engineering Support Chat API",
    version="1.0"
)


# health api to check Server health
@app.get("/health")
async def get_health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        response = await chat_chain.ainvoke({"question": request.message})
    
    except Exception as exc:
        logger.exception("LLM request failed")
        
        raise HTTPException(
            status_code=502,
            details="AI service temporarily unavailable"
        ) from exc
    
    usage = response.usage_metadata or {}
    
    return ChatResponse(
        reply=response.content,
        model=response.response_metadata.get("model_name", MODEL_NAME),
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens")
    )
   