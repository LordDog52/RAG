import tiktoken

def MaximumToken(retrieved_chunks : list, max_tokens: int):
    enc = tiktoken.encoding_for_model("gpt-4o")
    text = ' '.join(retrieved_chunks)
    token_count = len(enc.encode(text))
    if token_count <= max_tokens:
        pass
    else:
        raise ValueError(f"Total tokens of retrieved chunks {token_count} exceed the maximum limit of {max_tokens} tokens.")

def remove_duplicate_chunks(retrieved_chunks : list):
    unique_chunks = list(dict.fromkeys(retrieved_chunks))
    return unique_chunks

def fallback_message(retrieved_chunks):
    if not retrieved_chunks:
        return True
    else:
        return False
