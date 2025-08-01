# Agent + Tools + Memory and include Pydantic for structured tool inputs
# clt+R
from langchain.agents import initialize_agent, Tool, AgentType
from langchain.chains.conversation.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI
from pydantic import BaseModel
from typing import Type
import os

# Step 0 Define key

with open(r"D:\desktop\Key_GEN_AI.txt","r") as f:
    os.environ["OPENAI_API_KEY"] = f.read().strip()

# Step 1 Define Input Schema with Pydantic
class AddInput(BaseModel):
    a: int
    b: int

# Step 3: Create the function for tool
def add_numbers(input_str: str) -> str:
    try:
        a, b = [int(i.strip()) for i in input_str.split(",")]
        return str(a + b)
    except Exception as e:
        return f"Error: {str(e)}"

# Step 4: Wrap function into a langchain Tool:

add_tool = Tool(
    name="Add Two Numbers",
    func=add_numbers,
    description="Use this tool to add two integers a and b.",

)

# Step 5 : Add memory
memory = ConversationBufferMemory(memory_key= "chat_history",return_messages=True)

# Step 6: Load LLM
llm = ChatOpenAI(temperature=0)

# Step 7: Initialize Agent with Tool + memory
agent = initialize_agent(
    tools=[add_tool],
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)

# Step 8 Run the agent

if __name__ == "__main__":
    print(agent.invoke("Add 15 and 27"))
