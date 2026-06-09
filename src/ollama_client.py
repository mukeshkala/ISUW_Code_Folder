import requests

BASE = "http://localhost:11434"  # Ollama local API base :contentReference[oaicite:4]{index=4}

class OllamaError(RuntimeError):
    pass

def embed(model: str, inputs: list[str]) -> list[list[float]]:
    """
    Calls Ollama embeddings endpoint (local). :contentReference[oaicite:5]{index=5}
    """
    payload = {"model": model, "input": inputs}
    try:
        r = requests.post(f"{BASE}/api/embed", json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        return data["embeddings"]
    except Exception as e:
        raise OllamaError(f"Ollama embed failed: {e}")