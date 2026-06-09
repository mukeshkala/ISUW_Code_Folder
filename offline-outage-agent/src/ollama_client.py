import requests

BASE = "http://localhost:11434"  # Ollama local API base :contentReference[oaicite:4]{index=4}

class OllamaError(RuntimeError):
    pass

def embed(model: str, inputs: list[str]) -> list[list[float]]:
    """
    Calls Ollama embeddings endpoint (local).

    Prefer the newer batch /api/embed endpoint, and fall back to the older
    /api/embeddings endpoint when the local Ollama build does not expose it.
    """
    payload = {"model": model, "input": inputs}
    try:
        r = requests.post(f"{BASE}/api/embed", json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        return data["embeddings"]
    except requests.exceptions.HTTPError as e:
        if e.response is None or e.response.status_code != 404:
            raise OllamaError(f"Ollama embed failed: {e}") from e
    except Exception as e:
        raise OllamaError(f"Ollama embed failed: {e}") from e

    embeddings = []
    for text in inputs:
        try:
            r = requests.post(
                f"{BASE}/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=120,
            )
            r.raise_for_status()
            data = r.json()
            embeddings.append(data["embedding"])
        except Exception as e:
            raise OllamaError(f"Ollama legacy embed failed: {e}") from e
    return embeddings
