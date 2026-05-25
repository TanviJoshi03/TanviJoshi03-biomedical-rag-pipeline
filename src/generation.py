"""
LLM generation via Ollama's REST API.
Ollama must be running locally: `ollama serve` (starts automatically on Mac after install).
"""
import requests
import config


PROMPT_TEMPLATE = """\
You are a biomedical research assistant. Answer the question below using ONLY the provided context.
If the context does not contain enough information, say "I don't have enough information to answer this."

Context:
{context}

Question: {question}

Answer:"""


def build_context(retrieved: list[tuple]) -> str:
    """Format retrieved (chunk, score) pairs into a numbered context block."""
    parts = []
    for i, (chunk, score) in enumerate(retrieved, 1):
        parts.append(f"[{i}] (PMID {chunk.pmid}) {chunk.text}")
    return "\n\n".join(parts)


def generate(question: str, retrieved: list[tuple], model: str = config.OLLAMA_MODEL) -> str:
    """Call Ollama and return the generated answer string."""
    context = build_context(retrieved)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,    # low temperature for factual grounding
            "num_predict": 512,
        },
    }
    try:
        resp = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()
    except requests.exceptions.ConnectionError:
        return (
            "[ERROR] Cannot connect to Ollama. "
            "Make sure Ollama is installed and running: `ollama serve`"
        )
