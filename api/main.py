from dotenv import load_dotenv
import os
import sys
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Form, Request
import shutil
from langchain_ollama import ChatOllama
import tempfile
from pydantic import BaseModel
from typing import List
from rag_service import ingestion_pipeline, embedding, pgvector_instantiation, retrieval, generate_answer, load_document, prompt_template, chunked
import time
import spacy
import uuid
from pathlib import Path
from langchain_core.documents import Document
from langchain_postgres import PGVector
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from safeguards.safeguards import MaximumToken, remove_duplicate_chunks, fallback_message

load_dotenv()  # read from .env file

# FastAPI
app = FastAPI(docs_url="/")

# store variable once for app lifetime
app.state.nlp = spacy.load("en_core_web_sm")
# Initialize Embedder
app.state.embeddings = embedding(os.getenv("NVIDIA_API_KEY"))
# Initialize PGVector and embedder
app.state.avectors_stores = PGVector(
        embeddings=app.state.embeddings,
        collection_name="my_collection",
        connection=f"postgresql+{os.getenv("DB_DRIVER")}://{os.getenv("DB_USER")}:{os.getenv("DB_PASSWORD")}@{os.getenv("DB_HOST")}:{os.getenv("DB_PORT")}/{os.getenv("DB_NAME")}",
        use_jsonb=True,
        async_mode=True
    )
# Initialize PGVector and embedder
app.state.vectors_stores = PGVector(
        embeddings=app.state.embeddings,
        collection_name="my_collection",
        connection=f"postgresql+{os.getenv("DB_DRIVER")}://{os.getenv("DB_USER")}:{os.getenv("DB_PASSWORD")}@{os.getenv("DB_HOST")}:{os.getenv("DB_PORT")}/{os.getenv("DB_NAME")}",
        use_jsonb=True
    )
# Request body model
class request(BaseModel):
    model: str = "deepseek-r1:1.5b"
    reasoning: bool = True
    question: str
    top_k: int

class response(BaseModel):
    answer: str
    retrieved_chunks: list
    latency_s: float
    metadata: dict

class FallbackMessage(Exception):
    pass

@app.post("/chat")
async def chat_bot(
    request: Request,
    model_name: str = Form("deepseek-r1:1.5b"),
    reasoning: bool = Form(True),
    question: str = Form(...),
):
    try:
        # store model in request.state (request-only)
        request.state.model = ChatOllama(
            model=model_name,
            reasoning=reasoning,
            temperature=0,
        )

        start = time.perf_counter()
        response = await request.state.model.ainvoke(question)
        end = time.perf_counter()
        retrieval_time_s = end - start
        return {
            "model": request.state.model.model,
            "answer": response.content,
            "model instantiation time": retrieval_time_s
        }

    except Exception as e:
        return {"Error": str(e)}


# POST example: receive JSON and respond using data
@app.post("/rag/query")
async def retrieval_generate_answer(request: Request, query_request: request):
    try:
        # Check if the model or reasoning has changed
        request.state.model = ChatOllama(
            model=query_request.model,
            reasoning=query_request.reasoning,
            temperature=0,
        )
        
        # Perform retrieval and generation
        start1 = time.perf_counter()

        # Document Embedder
        start = time.perf_counter()
        
        # Retrieval relevant documents
        retrieved_chunks = await app.state.avectors_stores.asimilarity_search_by_vector(
            app.state.embeddings.embed_query(query_request.question),
            k=query_request.top_k
        )
        end = time.perf_counter()
        retrieval_time_s = end - start

        # Raise error when no useful context
        if fallback_message(retrieved_chunks):
            raise FallbackMessage("No useful context retrieved!")
        
        # Raise error when above Maximum token limit on retrieved context
        MaximumToken(retrieved_chunks=[chunk.page_content for chunk in retrieved_chunks], max_tokens=10000)
        
        # Generate Answer
        results = await request.state.model.ainvoke(prompt_template(retrieved_chunks, query_request.question))

        end1 = time.perf_counter()
        latency = end1 - start1
        
        # reference metadata
        metadata_summary = {}
        for i in retrieved_chunks:
            if metadata_summary == {}:
                metadata_summary[f"{i.metadata["filename"]}"] = [[i.metadata["page_number"]], i.metadata["filetype"], i.metadata["languages"], i.metadata["last_modified"]]
            elif i.metadata["filename"] in metadata_summary:
                metadata_summary[f"{i.metadata["filename"]}"][0].append(i.metadata["page_number"])
            else:
                metadata_summary[f"{i.metadata["filename"]}"] = [[i.metadata["page_number"]], i.metadata["filetype"], i.metadata["languages"], i.metadata["last_modified"]]


        
        # Prepare response
        response_data = response(
            answer=results.content,
            retrieved_chunks= remove_duplicate_chunks(retrieved_chunks=[chunk.page_content for chunk in retrieved_chunks]),
            retrieved_metadata=[chunk.metadata for chunk in retrieved_chunks],
            latency_s=latency,
            metadata={
                "model":request.state.model.model,
                "retrieval_time_s": retrieval_time_s,
                "retrieved_summary": metadata_summary
            }
        )

        return response_data
    except FallbackMessage as Fall:
        return {"Message": f"{Fall}"}
    except ValueError as e:
        return {"Error message": f"{e}"}
# POST example: receive JSON and respond using data
@app.post("/rag/document")
async def document_ingestion(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    pdf_strategy: str = Form("hi_res"),
):
    # Create unique temp directory
    request_id = str(uuid.uuid4())
    temp_dir = Path(tempfile.gettempdir()) / f"upload_{request_id}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    saved_files = []

    for file in files:
        # Sanitize filename
        filename = Path(file.filename).name
        file_path = temp_dir / filename

        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        saved_files.append(str(file_path))
        #background_tasks.add_task(os.remove, str(file_path))

    # Cleanup whole directory after response
    #background_tasks.add_task(shutil.rmtree, temp_dir)
    
    # Add document to db
    try:
        '''
        ingestion_pipeline(
            path=saved_files, 
            nvidia_api_key=os.getenv("NVIDIA_API_KEY"), 
            character_limit=1000, 
            nlp=app.state.nlp, 
            vectors_stores=app.state.vectors_stores,
            pdf_strategy=pdf_strategy,
            text_chunking_strategy="sentence"
        )
        '''
        background_tasks.add_task(ingestion_pipeline, saved_files, os.getenv("NVIDIA_API_KEY"), 1000, pdf_strategy, "sentence", app.state.vectors_stores, app.state.nlp)
        background_tasks.add_task(shutil.rmtree, temp_dir)
        return {"File": f"{", ".join([file.filename for file in files])} uploaded and ingestion still in process."}
    except Exception as e:
        return {"Error": f"{e}"}


