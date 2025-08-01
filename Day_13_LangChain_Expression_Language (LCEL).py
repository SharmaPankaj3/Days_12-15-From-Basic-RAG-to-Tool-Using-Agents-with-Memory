# Objective
# To learn and implement the LangChain Expression Language (LCEL), which is a more modular and declarative way to build chains using LangChain.
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
import os


#  Step 0. Load API key
with open(r"D:\desktop\Key_GEN_AI.txt", "r") as f:
    os.environ["OPENAI_API_KEY"] = f.read().strip()
    OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]



llm = ChatOpenAI()
prompt = ChatPromptTemplate.from_template("Translate this to hindi: {input}")
parser = StrOutputParser()
chain = prompt| llm | parser

result = chain.invoke({"input": "Good morning. How are you"})
print(result)

inputs = [
    {"input": "How is the weather today?"},
    {"input":"I am going to the market."},
    {"input": "{Please call me in the evening."},
    {"input":"I am mad at you."}
]

results = chain.batch(inputs)

for i, j in enumerate(results,1):
    print(f"{i}.{j}")


with open(r"D:\desktop\RAG Coding_Hybrid Search_Reranking\Summary_Pankaj.txt","r",encoding="utf-8") as file:
    english_paragraph = file.read()

translated = chain.invoke({"input": english_paragraph})

with open(r"D:\desktop\RAG Coding_Hybrid Search_Reranking\Summary_Pankaj_translate.txt","w",encoding="utf-8") as file:
    file.write(translated)

print("Translation complete")

# QA with Retriever in LCEL

from langchain_openai import OpenAIEmbeddings
#from langchain.vectorstores import FAISS
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter

# load the document
loader = TextLoader(r"D:\desktop\RAG Coding_Hybrid Search_Reranking\Summary_Pankaj.txt",encoding= 'utf-8')
docs = loader.load()
# Split it
text_splitter = CharacterTextSplitter(chunk_size=500,chunk_overlap=50)
documents = text_splitter.split_documents(docs)

# create embedding:
embeddings_model = OpenAIEmbeddings()

# Create vector store
vectorstore = FAISS.from_documents(documents,embeddings_model)
from langchain_core.runnables import RunnableParallel,RunnablePassthrough
retriever = vectorstore.as_retriever()
template= "Answer based on context:\n{context}\nQuestion:{question}"
prompt = ChatPromptTemplate.from_template(template)
chain = RunnableParallel({
    "context":retriever,
    "question": RunnablePassthrough()
})| prompt | llm | parser

question = "what is the summary of the document"
response = chain.invoke(question)
print(response)
question = "So who is pankaj sharma"
response = chain.invoke(question)
print(response)
