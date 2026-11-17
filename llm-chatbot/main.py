import os
import logging

from uuid import UUID, uuid4
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (ChatPromptTemplate, MessagesPlaceholder)
from langchain_core.messages import HumanMessage, count_tokens_approximately
from pydantic import BaseModel, Field, field_validator
from fastapi import FastAPI, HTTPException, Request
from contextlib import asynccontextmanager

from psycopg_pool import AsyncConnectionPool
from langchain_postgres import PostgresChatMessageHistory

load_dotenv()


MODEL_NAME = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")


if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY is missing")


DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing")


# Application-level context budget
MAX_INPUT_TOKENS=3000
TOKEN_SAFETY_MARGIN=200


@asynccontextmanager
async def lifespan(app: FastAPI):

    pool = AsyncConnectionPool(
        conninfo=DATABASE_URL,
        min_size=1,
        max_size=5,
        open=False,
    )

    await pool.open(wait=True)

    try:
        async with pool.connection() as conn:
            await PostgresChatMessageHistory.acreate_tables(
                conn,
                "chat_history",
            )

        app.state.db_pool = pool

        yield

    finally:
        await pool.close()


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
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

# compose the langchain pipeline
chat_chain = prompts | model


# Pydantic class for Request Validation
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None 
    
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
    conversation_id: UUID
    input_tokens: int | None = None
    output_tokens: int | None = None


# Initializing FastAPI Server
app = FastAPI(
    title="Engineering Support Chat API",
    version="1.0",
    lifespan=lifespan
)


# health api to check Server health
@app.get("/health")
async def get_health():
    return {"status": "ok"}


# API endpoint to send the request for user questions
@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, http_request: Request):
    
    conversation_id = payload.conversation_id or uuid4()
    
    pool = http_request.app.state.db_pool
    
    try:
        async with pool.connection() as conn:
            
            history = PostgresChatMessageHistory(
                "chat_history",
                str(conversation_id),
                async_connection=conn,
            )
            
            previous_messages = await history.aget_messages()
        
    except Exception as exc:
        logger.exception("Failed to load chat history")
        
        raise HTTPException(
            status_code=503,
            detail="Conversation history unavailable"
        ) from exc
        
    
    try:
        response = await chat_chain.ainvoke(
            {"question": payload.message, "history": previous_messages}
            )
    
    except Exception as exc:
        logger.exception("LLM request failed")
        
        raise HTTPException(
            status_code=502,
            details="AI service temporarily unavailable"
        ) from exc
        
    try:
        async with pool.connection() as conn:
            
            history = PostgresChatMessageHistory(
                "chat_history",
                str(conversation_id),
                async_connection=conn,
            )
            
            await history.aadd_messages(
                [
                    HumanMessage(content=payload.message),
                    response
                ]
            )
    
    except Exception as exc:
        logger.exception("Failed to save chat history")
        
        raise HTTPException(
            status_code=503,
            detail="Failed to save conversation"
        ) from exc
    
    
    usage = response.usage_metadata or {}
    
    return ChatResponse(
        reply=response.content,
        model=response.response_metadata.get("model_name", MODEL_NAME),
        conversation_id=conversation_id,
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens")
    )

