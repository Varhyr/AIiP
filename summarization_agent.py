import os
import sys
from typing import List
from pypdf import PdfReader
import google.genai as genai
from dotenv import load_dotenv
import tiktoken
import re

# ---------------- CONFIG ----------------
MODEL_NAME = "gemini-2.5-flash-lite"
MAX_TOKENS_PER_CHUNK = 500
# ----------------------------------------


# ---------- FILE LOADING ----------
def load_text(filepath: str) -> str:
    if filepath.endswith(".txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    if filepath.endswith(".pdf"):
        reader = PdfReader(filepath)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text

    raise ValueError("Unsupported file type")


# ---------- TOKEN-AWARE CHUNKING ----------

def chunk_text(
    text: str,
    max_tokens: int,
    safety_margin: float = 0.8
) -> List[str]:
    encoder = tiktoken.get_encoding("cl100k_base")
    limit = int(max_tokens * safety_margin)

    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    chunks = []
    current_chunk = []
    current_tokens = 0

    # First attempt: paragraph-based
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    for para in paragraphs:
        para_tokens = len(encoder.encode(para))

        # Oversized paragraph → hard split
        if para_tokens > limit:
            words = para.split()
            for word in words:
                word_tokens = len(encoder.encode(word + " "))
                if current_tokens + word_tokens > limit:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = [word]
                    current_tokens = word_tokens
                else:
                    current_chunk.append(word)
                    current_tokens += word_tokens
            continue

        if current_tokens + para_tokens > limit:
            chunks.append(" ".join(current_chunk))
            current_chunk = [para]
            current_tokens = para_tokens
        else:
            current_chunk.append(para)
            current_tokens += para_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

# ---------- AGENT STEPS ----------
def summarize_chunk(client, model, text: str, idx: int) -> str:
    prompt = f"""
    You are a summarization agent.

    Summarize the following section.
    Preserve key facts, numbers, decisions, and definitions.
    Use concise bullet points.

    SECTION {idx}:
    {text}
    """
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    print(f"Chunk {idx} summarized")
    return response.text.strip()


def merge_summaries(client, model, summaries: List[str]) -> str:
    prompt = f"""
    Combine the following summaries into a coherent, structured summary.
    Remove redundancy and preserve logical flow.

    {chr(10).join(summaries)}
    """

    
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    return response.text.strip()


def refine_summary(client, model, summary: str) -> str:
    prompt = f"""
    Refine the summary below.
    Ensure clarity, completeness, and consistency.
    Rewrite in a few sentences.

    {summary}
    """
    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    return response.text.strip()

def get_api_client():
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    return client


# ---------- MAIN AGENT ----------
def run_agent(filepath: str):
    text = load_text(filepath)

    chunks = chunk_text(text, MAX_TOKENS_PER_CHUNK)
    client = get_api_client()

    chunk_summaries = []
    for i, chunk in enumerate(chunks, 1):
        chunk_summaries.append(summarize_chunk(client, MODEL_NAME, chunk, i))

    for summ in chunk_summaries:
        print("\n" + "-" * 70)
        print(summ)
        print("-" * 70)


    merged = merge_summaries(client, MODEL_NAME, chunk_summaries)
    print("\n" + "=" * 70)
    print("MERGED SUMMARY")
    print("=" * 70) 
    print(merged)
    print("=" * 70)


    final_summary = refine_summary(client, MODEL_NAME, merged)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(final_summary)


# ---------- ENTRY ----------
if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: python summarization_agent.py <file.pdf|file.txt>")
        sys.exit(1)
    load_dotenv()
    run_agent(sys.argv[1])
