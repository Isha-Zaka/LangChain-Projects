from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# initialize the chat message history 
# (which creates python list in application memory)
history = InMemoryChatMessageHistory()

# initializing the Chat model using provider specific class ChatGroq
model = ChatGroq(
    model="openai/gpt-oss-20b"
    )


# creatign dynamic prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. "
        "Explain technical concepts clearly and simply."),
    MessagesPlaceholder(variable_name="history") ,
    ("human", "{question}")
])

# created parser to extract string from the LLM response 
parser = StrOutputParser()


# chain to invoke the pipeline
chain = prompt | model | parser


# function to invoke the LCEL pipeline to send query
def get_ai_response(question: str) -> str:
    
    response = chain.invoke({
        "question": question,
        "history": history.messages
        })
    
    history.add_messages([
        HumanMessage(content=question),
        AIMessage(content=response)
    ])
    
    return response


print("Ask the question from AI")

# created the loop to get input
while True:
    query = input("You: ").strip()
    
    if query.lower() == "exit":
        break
    
    if not query:
        continue
    
    response = get_ai_response(query)
    
    print(f"AI: {response}")
