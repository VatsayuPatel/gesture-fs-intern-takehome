"""
Document Q&A Pipeline — YOUR WORK GOES HERE.

The knowledge base (loading, chunking, vector store) is already built
for you in knowledge_base.py. Your job is to:

  1. Retrieve relevant chunks and generate an answer
  2. Wire it up into an interactive CLI

Useful docs:
  - Vector store search: https://python.langchain.com/docs/how_to/vectorstores/
  - HuggingFace pipelines: https://python.langchain.com/docs/integrations/llms/huggingface_pipelines/
"""

import argparse
import glob
import os
from typing import Any, Callable, Dict, List

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.knowledge_base import build_knowledge_base


# ──────────────────────────────────────────────
# Provided: local LLM (no API key needed)
# ──────────────────────────────────────────────
def get_llm() -> Callable[[str], List[Dict[str, str]]]:
    """Return a callable local LLM using flan-t5-base.

    Downloads ~1GB on first run, then cached.
    Usage:
        llm = get_llm()
        result = llm("What color is the sky?")
        print(result[0]["generated_text"])  # "blue"
    """
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    def generate(prompt: str) -> List[Dict[str, str]]:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(**inputs, max_new_tokens=150)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return [{"generated_text": text}]

    return generate


# ──────────────────────────────────────────────
# Provided: prompt template
# ──────────────────────────────────────────────
PROMPT_TEMPLATE = """You are a helpful assistant for a marketing agency. Use the following context to answer the client's question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Client question: {question}

Answer:"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 1: Implement ask_question
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def ask_question(vector_store: Any, llm: Callable[[str], List[Dict[str, str]]], question: str) -> Dict[str, Any]:
    """Retrieve relevant chunks and generate an answer.

    Steps:
      1. Use vector_store.similarity_search(question, k=3) to get
         the top 3 most relevant document chunks.
      2. Combine the chunk text into a single context string.
         (Hint: each chunk has a .page_content attribute)
      3. Format the PROMPT_TEMPLATE with the context and question.
      4. Pass the formatted prompt to llm(...) and extract the
         generated text from the result.

    Args:
        vector_store: FAISS vector store from knowledge_base.py
        llm: Callable from get_llm()
        question: The user's question string

    Returns:
        dict with two keys:
            "answer"  -> str: the generated answer
            "sources" -> list[str]: the chunk texts that were retrieved
    """
    # 1. Retrieve top 3 relevant chunks
    docs = vector_store.similarity_search(question, k=3)

    # 2. Extract their text and build a context
    sources: List[str] = [doc.page_content for doc in docs]
    context = "\n\n".join(sources)

    # 3. Format the prompt
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    # 4. Call the LLM and extract the generated text
    result = llm(prompt)
    answer = ""
    if isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
        answer = result[0].get("generated_text", "").strip()
    else:
        # Fallback for unexpected LLM return shapes
        answer = str(result).strip()

    return {"answer": answer, "sources": sources}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TODO 2: Complete the interactive loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def run_single_query(data_dir: str, question: str) -> Dict[str, Any]:
    """Build KB and LLM, answer a single question, and return the result.

    This helper is useful for tests and for the --query CLI mode.
    """
    # Validate data directory
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Quick check: ensure there is at least one .txt file
    txt_files = glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True)
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in data directory: {data_dir}")

    vector_store = build_knowledge_base(data_dir)
    llm = get_llm()
    return ask_question(vector_store, llm, question)


def main():
    """Interactive Q&A loop.

    Steps:
      1. Build the knowledge base using build_knowledge_base()
         with the data/ directory path.
      2. Load the LLM using get_llm().
      3. Start a loop that:
         - Prompts the user for a question with input()
         - Exits if they type "quit"
         - Calls ask_question() with their input
         - Prints the retrieved sources and the answer
    """
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")

    parser = argparse.ArgumentParser(description="Interactive Q&A for agency docs")
    parser.add_argument("--query", "-q", help="Single question to answer and exit", type=str)
    args = parser.parse_args()

    if args.query:
        try:
            result = run_single_query(data_dir, args.query)
        except Exception as e:
            print(f"Error: {e}")
            return

        print("\n📄 Sources:")
        for i, src in enumerate(result.get("sources", []), start=1):
            preview = src.strip().replace("\n", " ")
            if len(preview) > 200:
                preview = preview[:200].rstrip() + "..."
            print(f"  {i}. {preview}")

        print("\n💬 Answer:")
        print(f"{result.get('answer', '')}\n")
        return

    # Interactive mode: validate data dir first
    try:
        txt_files = glob.glob(os.path.join(data_dir, "**", "*.txt"), recursive=True)
        if not txt_files:
            print(f"Error: no .txt files found in data directory: {data_dir}")
            return
    except Exception as e:
        print(f"Error checking data directory: {e}")
        return

    # Build knowledge base and load LLM once
    try:
        vector_store = build_knowledge_base(data_dir)
        llm = get_llm()
    except Exception as e:
        print(f"Failed to initialize knowledge base or LLM: {e}")
        return

    print("Interactive Q&A — type a question or 'quit' to exit.")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if question.lower() == "quit":
            print("Goodbye!")
            break

        if question == "":
            print("Please enter a question or 'quit' to exit.")
            continue

        result = ask_question(vector_store, llm, question)

        # Print sources and answer
        print("\n📄 Sources:")
        for i, src in enumerate(result.get("sources", []), start=1):
            # Show a short preview (first 200 chars) to keep output readable
            preview = src.strip().replace("\n", " ")
            if len(preview) > 200:
                preview = preview[:200].rstrip() + "..."
            print(f"  {i}. {preview}")

        print("\n💬 Answer:")
        print(f"{result.get('answer', '')}\n")


if __name__ == "__main__":
    main()