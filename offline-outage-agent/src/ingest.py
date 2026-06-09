from pathlib import Path
import json, csv
import chromadb

from ollama_client import embed

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DB_PATH = ROOT / "chroma_db"

EMBED_MODEL = "embeddinggemma"
COLLECTION = "oil_gas_knowledge"

def chunk_text(text: str, chunk_size: int = 700) -> list[str]:
    """Simple chunking for markdown/json text."""
    text = text.replace("\r\n", "\n")
    parts, buf = [], ""
    for line in text.split("\n"):
        if len(buf) + len(line) + 1 > chunk_size:
            if buf.strip():
                parts.append(buf.strip())
            buf = line + "\n"
        else:
            buf += line + "\n"
    if buf.strip():
        parts.append(buf.strip())
    return parts

def read_docs():
    docs = []

    # SOP
    sop = (DATA / "SOP_Oil_Gas_Incident_Response.md").read_text(encoding="utf-8")
    for i, c in enumerate(chunk_text(sop)):
        docs.append((f"sop:SOP_Oil_Gas_Incident_Response.md:{i}", c, {"type": "sop", "source": "SOP_Oil_Gas_Incident_Response.md"}))

    # Stakeholder templates
    tmpl = (DATA / "Stakeholder_Templates.md").read_text(encoding="utf-8")
    for i, c in enumerate(chunk_text(tmpl)):
        docs.append((f"tmpl:Stakeholder_Templates.md:{i}", c, {"type": "templates", "source": "Stakeholder_Templates.md"}))

    # Past incidents (each incident as one doc)
    incidents = json.loads((DATA / "Past_Incidents.json").read_text(encoding="utf-8"))
    for inc in incidents:
        text = (
            f"Incident {inc['incident_id']}: {inc['summary']}\n"
            f"Production impact BOE/day: {inc.get('production_impact_boe_day', inc.get('impact_customers', 0))}\n"
            f"Actions taken: {', '.join(inc['actions_taken'])}\n"
            f"Resolution: {inc['resolution']}\n"
            f"Lessons: {inc['lessons']}"
        )
        docs.append((f"inc:{inc['incident_id']}:0", text, {"type": "incident", "source": inc["incident_id"]}))

    # Asset register rows (each asset as one doc)
    with (DATA / "Asset_Register.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (
                f"Asset {row['asset_id']} ({row['asset_type']}). "
                f"Site: {row['site']}. Area: {row['area']}. Criticality: {row['criticality']}."
            )
            docs.append((f"asset:{row['asset_id']}:0", text, {"type": "asset", "source": row["asset_id"]}))

    return docs

def main():
    # Persistent local Chroma client (stores data on disk) :contentReference[oaicite:6]{index=6}
    client = chromadb.PersistentClient(path=str(DB_PATH))
    col = client.get_or_create_collection(COLLECTION)

    items = read_docs()
    ids = [x[0] for x in items]
    texts = [x[1] for x in items]
    metas = [x[2] for x in items]

    vectors = embed(EMBED_MODEL, texts)

    # clean + add
    try:
        col.delete(where={})
    except Exception:
        pass

    col.add(ids=ids, documents=texts, metadatas=metas, embeddings=vectors)
    print(f"✅ Ingested {len(ids)} chunks into Chroma collection '{COLLECTION}' at {DB_PATH}")

if __name__ == "__main__":
    main()
