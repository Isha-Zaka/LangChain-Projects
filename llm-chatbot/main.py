
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
)

# 1. Load environment variables
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Missing GROQ_API_KEY in .env")

# 2. Initialize LLM
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
)

# 3. System instructions
SYSTEM_PROMPT = """
You are a helpful AI Engineering tutor.

- Explain Python, GenAI, and agentic AI concepts.
- Use simple English.
- Provide examples when helpful.
- Keep answers concise.
"""

# 4. Initialize conversation history
messages = [
    SystemMessage(content=SYSTEM_PROMPT)
]

print("AI Engineering Chatbot ")
print("Commands: exit, /reset\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        break

    if question.lower() == "/reset":
        messages = [
            SystemMessage(content=SYSTEM_PROMPT)
        ]
        print("Conversation cleared.\n")
        continue

    if not question:
        continue

    # 5. Create the current user message
    user_message = HumanMessage(content=question)

    # 6. Send previous messages + current question
    try:
        response = model.invoke(
            [*messages, user_message]
        )
    except Exception as exc:
        print(f"Request failed: {exc}\n")
        continue

    # 7. Save both messages after successful response
    messages.extend([
        user_message,
        response,
    ])

    # 8. Display the response
    print(f"AI: {response.content}\n")
