from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key from .env file
load_dotenv()

# STEP 1: Load PDF
loader = PyPDFLoader("data/company.pdf")
documents = loader.load()

print("PDF Loaded Successfully")

# STEP 2: Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

print(f"Total Chunks Created: {len(chunks)}")

# STEP 3: Create Embedding Model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 4: Store Embeddings in ChromaDB
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

print("Embeddings Stored Successfully")

# STEP 5: Create Retriever
retriever = vector_db.as_retriever()

# STEP 6: Load Gemini Model
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.3
)

# STEP 7: Ask User Question
query = input("Ask your question: ")

# STEP 8: Retrieve Relevant Documents
docs = retriever.invoke(query)

# Combine retrieved text
context = "\n".join([doc.page_content for doc in docs])

# STEP 9: Create Prompt
prompt = f"""
Answer the question only using the context below.

Context:
{context}

Question:
{query}
"""

# STEP 10: Generate Response
response = llm.invoke(prompt)

# STEP 11: Print Final Answer
print("\nFINAL ANSWER:\n")

print(response.content)