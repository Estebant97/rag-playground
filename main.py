import ollama


# constants
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'
CHUNK_SIZE = 250
CHUNK_OVERLAP = 50


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.replace('\n', ' ').split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = ' '.join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


# Each element in the VECTOR_DB is a tuple (chunk, embedding)
VECTOR_DB = []


def add_chunk_to_database(chunk):
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
    VECTOR_DB.append((chunk, embedding))


def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x ** 2 for x in a) ** 0.5
    norm_b = sum(x ** 2 for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def retrieve(query, top_n=3, min_similarity=0.25):
    if not VECTOR_DB:
        raise RuntimeError('Vector database is empty; add chunks before querying.')

    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))

    similarities.sort(key=lambda item: item[1], reverse=True)
    top_chunks = similarities[:top_n]
    if not top_chunks:
        return []

    best_similarity = top_chunks[0][1]
    if best_similarity < min_similarity:
        print('Warning: similarity below threshold, using best available context.')
    return top_chunks


with open('book.txt', 'r', encoding='utf-8') as file:
    raw_text = file.read()
chunks = chunk_text(raw_text)
print(f'loaded {len(chunks)} chunks')

for idx, chunk in enumerate(chunks, start=1):
    add_chunk_to_database(chunk)
    print(f'Added chunk {idx}/{len(chunks)} to the database')


def format_context_chunks(chunks_with_scores):
    if not chunks_with_scores:
        return ''
    return "\n".join(f' - {chunk}' for chunk, _ in chunks_with_scores)


def main():
    input_query = input('Ask me a question: ')
    retrieved_knowledge = retrieve(input_query)

    if not retrieved_knowledge:
        print('No relevant context found; try rephrasing your question.')
        return

    print('Retrieved knowledge:')
    for chunk, similarity in retrieved_knowledge:
        print(f' - (similarity: {similarity:.2f}) {chunk}')

    contexts = format_context_chunks(retrieved_knowledge)
    instruction_prompt = f"""You are a helpful chatbot.
Use only the following pieces of context to answer the question.
Don't make up any new information:
{contexts}"""

    stream = ollama.chat(
        model=LANGUAGE_MODEL,
        messages=[
            {'role': 'system', 'content': instruction_prompt},
            {'role': 'user', 'content': input_query},
        ],
        stream=True,
    )

    print('Chatbot response:')
    for chunk in stream:
        print(chunk['message']['content'], end='', flush=False)


if __name__ == '__main__':
    main()
