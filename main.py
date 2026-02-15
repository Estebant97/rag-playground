import argparse
import re
from typing import Dict, List

import ollama

# constants
EMBEDDING_MODEL = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "DeepSeek-R1"
CHUNK_SIZE = 250
CHUNK_OVERLAP = 50


def chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    words = text.replace("\n", " ").split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


# Each element in the VECTOR_DB is a tuple (chunk, embedding)
VECTOR_DB: List[tuple] = []


def add_chunk_to_database(chunk: str) -> None:
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)["embeddings"][0]
    VECTOR_DB.append((chunk, embedding))


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x**2 for x in a) ** 0.5
    norm_b = sum(x**2 for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def retrieve(query: str, top_n: int = 3, min_similarity: float = 0.25) -> List[tuple]:
    if not VECTOR_DB:
        raise RuntimeError("Vector database is empty; add chunks before querying.")

    query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)["embeddings"][0]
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
        print("Warning: similarity below threshold, using best available context.")
    return top_chunks


def load_vector_database(chunks: List[str], label: str) -> None:
    VECTOR_DB.clear()
    for idx, chunk in enumerate(chunks, start=1):
        add_chunk_to_database(chunk)
        print(f"Added {label} {idx}/{len(chunks)} to the database")


def format_context_chunks(chunks_with_scores: List[tuple]) -> str:
    if not chunks_with_scores:
        return ""
    return "\n".join(f" - {chunk}" for chunk, _ in chunks_with_scores)


def parse_sections(text: str) -> List[Dict[str, str]]:
    pattern = re.compile(r"(LETTER\s+[IVXLCDM]+\.?)")
    parts = pattern.split(text)
    sections: List[Dict[str, str]] = []
    intro = parts[0].strip()
    if intro:
        sections.append({"heading": "INTRO", "text": intro})
    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        content = parts[i + 1].strip() if i + 1 < len(parts) else ""
        sections.append({"heading": heading, "text": content})

    # Fallback for texts without LETTER headings: split by blank lines.
    if len(sections) <= 1:
        sections = []
        for idx, block in enumerate(re.split(r"\n\s*\n+", text), start=1):
            block = block.strip()
            if block:
                sections.append({"heading": f"SECTION {idx}", "text": block})
    return sections


def build_dag(sections: List[Dict[str, str]]) -> Dict[str, Dict[str, List[str]]]:
    graph: Dict[str, Dict[str, List[str]]] = {}
    for section in sections:
        graph[section["heading"]] = {"text": section["text"], "edges": []}
    for current, next_section in zip(sections, sections[1:]):
        graph[current["heading"]]["edges"].append(next_section["heading"])
    return graph


def describe_dag(graph: Dict[str, Dict[str, List[str]]]) -> None:
    print("Generated DAG overview:")
    for node_id, node_data in graph.items():
        edges = ", ".join(node_data["edges"]) if node_data["edges"] else "—"
        snippet = node_data["text"].replace("\n", " ")[:120].strip()
        print(f"{node_id} -> {edges} (snippet: {snippet or 'No text'})")


def build_dag_context(graph: Dict[str, Dict[str, List[str]]]) -> str:
    lines = []
    for node_id, node_data in graph.items():
        edges = ", ".join(node_data["edges"]) if node_data["edges"] else "—"
        lines.append(f"{node_id} -> {edges}")
    return "\n".join(lines)


def conversation_loop(prompt_header: str, static_context: str = "") -> None:
    print("Enter a question, or type 'exit' to end the session.")
    while True:
        input_query = input("Ask me a question: ").strip()
        if not input_query:
            print("Empty query; please type something or 'exit'.")
            continue
        if input_query.lower() in {"exit", "quit"}:
            print("Ending session.")
            break

        retrieved_knowledge = retrieve(input_query)
        if not retrieved_knowledge:
            print("No relevant context found; try rephrasing your question.")
            continue

        print("Retrieved knowledge:")
        for chunk, similarity in retrieved_knowledge:
            print(f" - (similarity: {similarity:.2f}) {chunk}")

        contexts = format_context_chunks(retrieved_knowledge)
        if static_context:
            contexts = f"DAG SUMMARY:\n{static_context}\n{contexts}"
        instruction_prompt = f"""{prompt_header}
Use only the following pieces of context to answer the question.
Don't make up any new information:
{contexts}"""

        stream = ollama.chat(
            model=LANGUAGE_MODEL,
            messages=[
                {"role": "system", "content": instruction_prompt},
                {"role": "user", "content": input_query},
            ],
            stream=True,
        )

        print("Chatbot response:")
        for chunk in stream:
            print(chunk["message"]["content"], end="", flush=False)
        print()


def run_rag(raw_text: str) -> None:
    chunks = chunk_text(raw_text)
    print(f"Loaded {len(chunks)} chunks")
    load_vector_database(chunks, label="chunk")
    conversation_loop("You are a helpful chatbot.")


def run_dag(raw_text: str) -> None:
    sections = parse_sections(raw_text)
    graph = build_dag(sections)
    print(f"Generated DAG with {len(graph)} nodes")
    describe_dag(graph)

    section_chunks: List[str] = []
    for section in sections:
        if section["text"]:
            node_header = f"Node: {section['heading']}\nEdges: {', '.join(graph[section['heading']]['edges']) or '—'}\n"
            node_text = f"{node_header}{section['text']}"
            section_chunks.extend(chunk_text(node_text))

    if not section_chunks:
        print("No section data found to index for DAG mode.")
        return

    print(f"Indexing {len(section_chunks)} section chunks")
    load_vector_database(section_chunks, label="section chunk")
    dag_context = build_dag_context(graph)
    conversation_loop(
        "You are a helpful chatbot referencing the DAG above.",
        static_context=dag_context,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RAG or DAG workflows over a text corpus."
    )
    parser.add_argument(
        "--dag",
        action="store_true",
        help="Generate a DAG from the text and answer questions about it",
    )
    parser.add_argument(
        "--rag",
        action="store_true",
        help="Use the default RAG pipeline (default behavior)",
    )
    args = parser.parse_args()

    if args.dag and args.rag:
        parser.error("Cannot pass both --dag and --rag simultaneously.")

    mode = "dag" if args.dag else "rag"
    with open("zelda-facts.txt", "r", encoding="utf-8") as file:
        raw_text = file.read()

    if mode == "dag":
        run_dag(raw_text)
    else:
        run_rag(raw_text)


if __name__ == "__main__":
    main()
