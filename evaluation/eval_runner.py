from dotenv import load_dotenv
from langchain_ollama import ChatOllama
import os
import sys
import os
import json
import time
import csv
import yaml
import tiktoken
# Get path to the task_3 folder
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

from api.rag_service import ingestion_pipeline, embedding, pgvector_instantiation
def generate_answer(results,user_question, model_name):    
    system_instructions = "You are a knowledgeable AI assistant. Always provide concise, accurate answers."
    context = "\n".join([doc.page_content for doc in results])
    warning = "If the information is uncertain, disputed, or unavailable, respond with: 'I don’t have enough reliable information to answer that'. Do not make up details or sources."
    prompt = f"{system_instructions + " " + warning}\n\nContext: \n{context}\n\nUser Question: {user_question}"
    model = ChatOllama(
        model=model_name,
        reasoning=True,
        temperature=0,
    )
    response = model.invoke(prompt).content
    return response

def retrieval(vectors_stores, embeddings, query, k):
    embed_query = embeddings.embed_query(query)
    results = vectors_stores.similarity_search_by_vector(
        embed_query,
        k=k
    )
    return results

def retrieval_and_generate(nvidia_api_key: str, question: str, top_k: int, model_name: str) -> str:
    
    # Document Embedder
    embeddings = embedding(nvidia_api_key)
    
    # Initialize PGVector
    vectors_stores = pgvector_instantiation("my_collection", embeddings)
    
    # Retrieval relevant documents
    results = retrieval(vectors_stores, embeddings, question, top_k)
    
    response = generate_answer(results, question, model_name)
    # Generate Answer
    return response, results

def retrieval_success(retrieved_chunks, expected_answer):
    expected_keywords = expected_answer.lower().split()[:3]  # first 3 keywords
    return any(keyword in " ".join(retrieved_chunks).lower() for keyword in expected_keywords)

def run_each_question(eval_dataset: str, top_k: int, model_name: str):
    # Open eval dataset
    with open(eval_dataset, "r") as f:
        data = json.load(f)
    
    # Initialize list to store results
    list_of_results = []
    list_of_times = []
    print(f"Answering Question using {model_name}\n")
    for i in range(0, len(data)):

        # Input question for LLM
        question = data[i]["question"]
        
        # Retrieval and Generate Answer
        start = time.perf_counter()
        answer, retrieved_chunks, DB_connect_time, embed_time, vector_search_time, response_generation_time = retrieval_and_generate_time(
            nvidia_api_key=os.getenv("NVIDIA_API_KEY"),
            question=question,
            top_k=top_k,
            model_name=model_name
        )
        end = time.perf_counter()
        elapsed = end - start
        print("Time taken for question", i+1, ":", elapsed, "seconds")

        # Store results
        expected_answer = data[i]["expected_answer"]
        retrieved_chunks = [chunk.page_content for chunk in retrieved_chunks]
        list_of_results.append([question, retrieved_chunks, answer, expected_answer])
        list_of_times.append([DB_connect_time, embed_time, vector_search_time, response_generation_time])

    return list_of_results, list_of_times

def llm_examination(model_name: str, list_of_results: list[str]):    
    # Initialize LLM
    model = ChatOllama(model=f"{model_name}", temperature=0, reasoning=False)

    # Initialize variables
    llm_evaluations = []
    retrieval_success_list = []
    print(f"\nLLM evaluation using {model_name}\n")
    # Evaluate each result
    for result in list_of_results:
        # Input for LLM evaluation
        user_question = result[0]
        retrieved_chunks = result[1]
        model_answer = result[2]
        expected_answer = result[3]
        # Retrieval success check
        retrieval_success_list.append(retrieval_success(retrieved_chunks, expected_answer))
        # LLM Evaluation
        start = time.perf_counter()
        prompt = f"Score the correctness of this answer from 1–5. Question: {user_question} Expected: {expected_answer} Answer: {model_answer}\nRespond with only a single number (1, 2, 3, 4, or 5)."
        evaluation = model.invoke(prompt).content
        end = time.perf_counter()
        elapsed = end - start
        print(f"Time taken for LLM evaluation for question {list_of_results.index(result) + 1}:", elapsed, "seconds")
        llm_evaluations.append(int(evaluation[0]))
    return llm_evaluations, retrieval_success_list

def retrieval_time(vectors_stores, embeddings, query, k):
    start = time.perf_counter()
    embed_query = embeddings.embed_query(query)
    end = time.perf_counter()
    embed_time = end - start
    start = time.perf_counter()
    results = vectors_stores.similarity_search_by_vector(
        embed_query,
        k=k
    )
    end = time.perf_counter()
    vector_search_time = end - start
    return results, embed_time, vector_search_time

def retrieval_and_generate_time(nvidia_api_key: str, question: str, top_k: int, model_name: str) -> str:
    
    # Document Embedder
    embeddings = embedding(nvidia_api_key)

    # Initialize PGVector
    start = time.perf_counter()
    vectors_stores = pgvector_instantiation("my_collection", embeddings)
    end = time.perf_counter()
    DB_connect_time = end - start

    # Retrieval relevant documents
    results, embed_time, vector_search_time = retrieval_time(vectors_stores, embeddings, question, top_k)
    
    # Generate Answer
    start = time.perf_counter()
    response = generate_answer(results, question, model_name)
    end = time.perf_counter()
    response_generation_time = end - start
    
    return response, results, DB_connect_time, embed_time, vector_search_time, response_generation_time

if __name__ == "__main__":

    load_dotenv()  # read from .env file
    # Load Document
    '''
    path = ["sample_data/A General Introduction to TCM.pdf"]

    # Ingest documents into the vector database
    ingestion_pipeline(path, os.getenv("NVIDIA_API_KEY"), os.getenv("UNSTRUCTURED_API_KEY"), 1000)
    '''

    # Run Each Question Through Your RAG For each question:
    print("Starting evaluation...\n")
    with open("optimization/test_configs.yaml", "r") as f:
        config = yaml.safe_load(f)

    model_answer = config["model_answer"]
    model_examiner = config["model_examiner"]

    
    results = [
        ["Question", "Retrieved Chunks", "Generated Answer", "Expected Answer", "Retrieval Success", "LLM Evaluation", "Top-k"]
    ]
    results_time = []
    results_summary = [
        ["Config", "Chunk size", "Overlap", "Top-k", "Retrieval Success Rate", "Average LLM Score (1-5)"]
    ]
    for i in range(0, len(config["configs_name"])):
        print(f'Running evaluation for config {config["configs_name"][i]} with top-k= {config["top-k"][i]}\n')
        # Run each question
        list_of_results, list_of_times = run_each_question(eval_dataset="evaluation/eval_dataset.json", top_k=config["top-k"][i], model_name=model_answer)
        # Evaluate with LLM
        llm_evaluations, retrieval_success_list = llm_examination(model_name=model_examiner, list_of_results=list_of_results)
        # Print Summary
        print("\nSummary\n")
        print(f'Total Questions: {len(list_of_results)}\n')
        print(f'LLM Evaluations: {llm_evaluations}\n')
        print(f'Retrieval Success rate: {sum(retrieval_success_list)/len(list_of_results)*100}%\n')
        print("---------------------------------------------\n")
        # Average chunk size initialization (encoder and chunk average size variables)
        enc = tiktoken.encoding_for_model("gpt-4o")  # choose your model
        chunks_avg = 0
        # Store detailed results
        for result in list_of_results:
            index = list_of_results.index(result)
            question = result[0]
            retrieved_chunks = result[1]
            generated_answer = result[2]
            expected_answer = result[3]
            chunks_avg += len(enc.encode(" ".join(retrieved_chunks)))
            retrieval_success_lists = retrieval_success_list[index]
            llm_evaluation = llm_evaluations[index]
            results.append([question, retrieved_chunks, generated_answer, expected_answer, retrieval_success_lists, llm_evaluation, config["top-k"][i]])
        # Store time for answering questions
        for times in list_of_times:
            results_time.append({ "Config": config["configs_name"][i], "Top-k": config["top-k"][i], "DB Connect Time": times[0], "Embedding Time": times[1], "Vector Search Time": times[2], "Response Generation Time": times[3] })
        # Calculate average chunk size
        chunks_avg = chunks_avg / (config["top-k"][i] * len(list_of_results))
        
        results_summary.append([config["configs_name"][i], f"{chunks_avg}", "0", config["top-k"][i], f"{sum(retrieval_success_list)/len(list_of_results)*100}%", f"{sum(llm_evaluations)/len(list_of_results)}"])
    
    # Save list to csv
    with open("evaluation/results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(results)
    print("Evaluation results saved to evaluation/results.csv")
    with open("optimization/results_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(results_summary)
    print("Evaluation results summary saved to optimization/results.csv")
    
    # Save time results to json1
    with open("profiling/profiling_logs.json", "w") as f:
        json.dump(results_time, f, indent=4)

    
    


        



