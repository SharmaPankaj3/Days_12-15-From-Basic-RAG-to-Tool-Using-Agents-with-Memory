# What is Memory in LangChain?
# In real conversations, we remember past interactions. Memory in LangChain helps agents remember previous inputs, outputs, or intermediate results.
# pip install -U langchain langchain-community langchain-openai
# pip install -U duckduckgo-search
from langchain.chains.conversation.memory import ConversationBufferMemory
from langchain.agents import Tool, initialize_agent, AgentType
# from langchain.agents.agent_toolkits import load_tools
from langchain_community.chat_models import ChatOpenAI
from langchain_openai import ChatOpenAI
from ddgs import DDGS
import os

with open(r"D:\desktop\Key_GEN_AI.txt","r") as f:
    os.environ["OPENAI_API_KEY"] = f.read().strip()

# Define search tool
def custom_ddgs_search(query: str) -> str:
    results_text = ""
    with DDGS() as ddgs:
        results = ddgs.text(query)
        for i, result in enumerate(results):
            if i >= 3:
                break
            results_text += f"{result['title']}: {result['href']}\n"
    return results_text


# wrap as langchain tool

ddgs_tool = Tool.from_function(
    name = "DuckDuckGoSearch",
    func=custom_ddgs_search,
    description="Search the web using DuckDuckGO for current information."
    )

memory = ConversationBufferMemory(memory_key="chat_history",return_messages=True)

llm = ChatOpenAI(temperature=0)
agent = initialize_agent(
    tools=[ddgs_tool],
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
                         memory=memory,
                         verbose=True,
                         handling_parsing_errors=True)
agent.invoke("Hi, I am pankaj.")

agent.invoke("What did i just say?")

agent.invoke("Who am I ?")

agent.invoke("Who is prime minister of india")
