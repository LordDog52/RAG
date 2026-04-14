# Set up environment
Download spacy model first for splitting text based on sentences. to run this command make sure the python version is < 12.3
```bash
# Download spacy model
python -m spacy download en_core_web_sm
```
# .env variable needed
NVIDIA_API_KEY="FILL_HERE"
DB_HOST="FILL_HERE"
DB_PORT="FILL_HERE"
DB_NAME="FILL_HERE"
DB_USER="FILL_HERE"
DB_PASSWORD="FILL_HERE"
DB_DRIVER=psycopg

# For window download tesseract from official web
```bash
# install tesseract for image text (linux)
sudo apt install tesseract-ocr
```
# install poppler (command for linux)
```bash
sudo apt install poppler-utils
```
# install libreoffice (needed if want to handle ppt file)
```bash
apt install libreoffice
```
# Run below command to run postgre in docker or you can run your database using same configurations.
```bash
# run bellow command or run container in docker desktop
docker run --name pgvector-container -e POSTGRES_USER=langchain -e POSTGRES_PASSWORD=langchain -e POSTGRES_DB=langchain -p 6024:5432 -d pgvector/pgvector:pg16
```
# docker ollama
```bash
docker run -d --name ollama-docker -p 11434:11434 -v ollama:/root/.ollama ollama/ollama
```

# docker command to install opensource model example llama3.1
```bash
# for installing model
docker exec -it ollama-docker  ollama pull llama3.1
```
# Run the code using fastapi
```bash
# Run main app (make sure cd contain main.py)
uvicorn main:app --reload
```

# RAG (Retrieval-Augmented Generation)
![6163642090173172552](https://github.com/user-attachments/assets/79b50319-2072-4e36-adea-f1a6eeaaf093)
image source : https://docs.langchain.com/oss/python/langchain/retrieval

RAG, or Retrieval-Augmented Generation, is an AI framework that boosts Large Language Models (LLMs) by connecting them to external data sources (like documents, databases, or the web) to provide more accurate, factual, and context-rich answers, acting like an "open-book" exam for the AI instead of relying solely on its internal memory.

# Load Document
The first step is we must load document into single string using below code. below code handle 3 type of data .pdf, .txt, and .md. for reading pdf file we use PyPDFLoader.
```bash
# Import Library
import os
from langchain_community.document_loaders import PyPDFLoader # type: ignore

def load_document(path : list[str]) -> str:
  raw_text = []
  for i in path:
  # Extract extension file
    extension = os.path.splitext(i)[1]
    # Check is it pdf, txt or md
    if extension in ['.pdf','.txt','.md']:

      # Load pdf
      if extension == '.pdf':
        loader = PyPDFLoader(i)
        docs = loader.load()
        raw_text.append(" ".join([i.page_content for i in docs]))
      
      # Load txt
      elif extension == '.txt':
        f = open(i)
        raw_text.append(f.read())

      # Load md
      else:
        f = open(f'{i}', 'r', encoding='utf-8')
        raw_text.append(f.read())

    # Raise Error
    else:
      raise Exception("File must be pdf, txt or md.")
    raw_text = " ".join([i for i in raw_text])
    
    return raw_text.replace("\x00", "")
```

# Split text into chunks
Theres many method to splitting text like length-based method by token or character or by semantic like sentences, paragraph or topic. Length-based method have disadvantages that is the context is not whole sometime the text splitted in mid sentence that make the chunks is not contain a full context. For semantic-based method it has disadvantages such as computationally expensive and may exceed token limit of model. So i use sentences-based method than apply some condition if the sentences is below the character limit it will concantenate with next sentences. Below is the command to split sentences.

```bash
import spacy # type: ignore
from langchain_core.documents import Document # type: ignore
```
then use spacy model en_core_web_sm. theres another spacy model en_core_web_trf that more accurate but we use en_core_web_sm because its more efficient.
```bash
def split_sentences(text : str) -> list[str]:
  # Use spacy model to split text into chunks based on sentences
  nlp = spacy.load("en_core_web_sm")
  #nlp.max_length = 3000000
  doc = nlp(text)
  sentences = [sent.text.strip() for sent in doc.sents]
  return sentences
```
Merge sentences if characters is below limit. if the combined sentences above limit it will use previous sentences.
```bash
def split_text(sentences: list[str], character_limit: int) -> list[str]:
    chunks = []
    i = 0

    while i < len(sentences):
        temp = sentences[i]

        # try to merge following sentences while under limit
        j = i + 1
        while j < len(sentences) and (len(temp) + len(sentences[j]) + 1) <= character_limit:
            temp += " " + sentences[j]
            j += 1

        chunks.append(temp)
        i = j  # move to the next unprocessed sentence

    return chunks
```
We change the list contained chunks into langchain document data type because it needed in that datatype to use vector_store in langchain.
```bash
def assign_ids_to_chunks(chunks: list[str]) -> list[Document]:
    docs = []
    for i in range(len(chunks)):
        doc = Document(page_content=chunks[i], metadata={"chunk_index": i})
        docs.append(doc)
    return docs
```

# Embedding
For Embedding we use llama-3.2-nv-embedqa-1b-v2 using NVIDIA API. embedding used to embed document that already processed into chunks and for user query. to use nvidia api for embedding its need [nvidia API Key](https://build.nvidia.com/nvidia/llama-3_2-nv-embedqa-1b-v2). below is function to use embedding model using langchain.
```bash
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings # type: ignore

def embedding(api_key):
    client = NVIDIAEmbeddings(
    model="nvidia/llama-3.2-nv-embedqa-1b-v2", 
    api_key=api_key, 
    truncate="NONE", 
    )
    return client
```
# Vector store
In this step we use pgvector librart in langchain for PostgreSQL database.

initiate connection to database. make sure the PostgreSQL already run and the database use below configuration.
- Host: localhost
- Port: 6024
- Initial Database: langchain
- Username: langchain
- Password: langchain

Below function is used to instantiate database using pgvector from langchain. it use embedding variable that created using previous function def embedding(api_key).
```bash
from langchain_postgres import PGVector # type: ignore

def pgvector_instantiation(collection_name, embeddings):
    # See docker command above to launch a postgres instance with pgvector enabled.
    connection = "postgresql+psycopg://langchain:langchain@localhost:6024/langchain"  # Uses psycopg3!

    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=connection,
        use_jsonb=True,
    )

    return vector_store
```
This function add document to database. the content and embedding vector will be stored. for id if not specified it will auto generated.
```bash
def add_documents_to_vector_store(vector_store, documents):
    vector_store.add_documents(documents)
```
# Retrieval
Retrieval process is receive input from user such as question (query) then use embedding model to transform query into embedding vector. The query embedding vector then compared with document embedding vector in database. i use similarity search by vector from langchain to find the embedding vector in database most similar with query embedding vector. it will return k chunks with most similar as retrieved context.
```bash
# Vector Search
def retrieval(vectors_stores, embeddings, query, k):
    embed_query = embeddings.embed_query(query)
    results = vectors_stores.similarity_search_by_vector(
        embed_query,
        k=k
    )
    return results
```
# Generate response
LLM used to generate respons is gemini, I user api from langchain to use gemini-2.5-flash model. Retrieved context from retrieval will be used as context for prompt. 

The prompt design follow below structure:
- System instruction
- Injected context
- User question
- Instruction to not fabricate information

Below function is used to generate respons based on prompt using gemini.
```bash
from langchain.chat_models import init_chat_model # type: ignore

def generate_answer(results,user_question):    
    system_instructions = "You are a knowledgeable AI assistant. Always provide concise, accurate answers."
    context = "\n".join([doc.page_content for doc in results])
    warning = "If the information is uncertain, disputed, or unavailable, respond with: 'I don’t have enough reliable information to answer that'. Do not make up details or sources."
    prompt = f"{system_instructions + " " + warning}\n\nContext: \n{context}\n\nUser Question: {user_question}"
    model = init_chat_model("google_genai:gemini-2.5-flash")
    response = model.invoke(prompt).content
    return response
```
# RAG_pipeline
from all function created before i create 2 function to run RAG. First is ingestion_pipeline then retrieval_and_generate.

First import all library needed
```bash
import os
from loading import load_document
from chunking import split_text, split_sentences, assign_ids_to_chunks
from embedding import embedding
from vector_store import pgvector_instantiation, add_documents_to_vector_store
from retrieval import retrieval
from generate import generate_answer
```
This function process document into chunks, embedding the chunks, and store document with embedding vector into database using vectore store.
```bash
def ingestion_pipeline(path: list[str], nvidia_api_key: str) -> None:
    
    # Load Document
    doc = load_document(path)
    
    # Chunking Document
    sentences = split_sentences(doc)
    chunks = split_text(sentences,1000)
    docs = assign_ids_to_chunks(chunks)
    
    # Document Embedder
    embeddings = embedding(nvidia_api_key)
    
    # Initialize PGVector
    vectors_stores = pgvector_instantiation("my_collection", embeddings)
    
    # Add Documents to Vector Store
    add_documents_to_vector_store(vectors_stores, docs)
```
This function retrieve context by user question then generate respons for user question using retrieved context as part of prompt. 
```bash
def retrieval_and_generate(nvidia_api_key: str, google_api_key: str, user_question: str) -> str:
    # Set Google API Key
    os.environ["GOOGLE_API_KEY"] = google_api_key
    
    # Document Embedder
    embeddings = embedding(nvidia_api_key)
    
    # Initialize PGVector
    vectors_stores = pgvector_instantiation("my_collection", embeddings)
    
    # Retrieval relevant documents
    results = retrieval(vectors_stores, embeddings, user_question, 5)
    # Generate Answer
    return generate_answer(results,user_question)
```
RAG backend will be integrated into streamlit for easier use.
