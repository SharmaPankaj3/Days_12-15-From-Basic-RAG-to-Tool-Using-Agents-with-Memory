# how to create the virtual env:
# step 1 python -m venv .venv
# step 2 .venv\Scripts\Activate.ps1
# step 3 notepad requirements.txt
# step 4 pip install -r requirements.txt
# to create the directory: mkdir   data
# pip install langchain langchain-community
# pip install faiss-cpu  # or chromadb if you want to use Chroma
# pip install sentence-transformers
# pip install huggingface_hub
# pip install openai
# pip install unstructured[all]  # if you want to use PDF/Doc loader
# pip install -U langchain-openai
import os
import langchain_community.vectorstores
import langchain.text_splitter
from langchain_community.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from sentence_transformers import CrossEncoder
# from langchain_openai import OpenAI
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

#  Step 0. Load API key
with open(r"D:\desktop\Key_GEN_AI.txt", "r") as f:
    os.environ["OPENAI_API_KEY"] = f.read().strip()
    OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
# Step 1: load the document
loader = TextLoader("documents.txt")
# load the data
document = loader.load()
# Step 2 : Chunk the documents
text_splitter = langchain.text_splitter.CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(document)
# Step 3: Generate embeddings
# pip install -U langchain-huggingface
from langchain_huggingface import HuggingFaceEmbeddings
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Step 4: Vector store using FAISS
vectorstore = langchain_community.vectorstores.FAISS.from_documents(docs, embeddings_model)

# Step 5: Semantic retrieval (top 10)
query = "What is LangChain used for?"
retrieved_docs = vectorstore.similarity_search(query,k =10)

# Step 6: Reranking using CrossEncoder
Cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Prepare input pairs
reranked_inputs = [[query,doc.page_content] for doc in retrieved_docs]
scores = Cross_encoder.predict(reranked_inputs)
ranked_docs= [doc for _,doc in sorted(zip(scores,retrieved_docs),reverse=True)]

# Step 7: Use top N docs for final context
top_K_docs = ranked_docs[:3]

# Step 8: Pass to openAI LLM for final answer
llm = OpenAI(openai_api_key=OPENAI_API_KEY,temperature=0)
qa_chain = RetrievalQA.from_chain_type(llm=llm,retriever=vectorstore.as_retriever(search_kwargs={"k":3}))

# Final answer
result = qa_chain.invoke(query)
print("\n Answer:")
print(result)