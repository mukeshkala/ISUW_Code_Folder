from __future__ import annotations

from pathlib import Path
import json
import uuid
from datetime import datetime
import re

import chromadb
import requests
from rich import print
from rich.panel import Panel


# -------------------------
# Config
# -------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DB_PATH = ROOT / "chroma_db"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

OLLAMA_BASE = "http://localhost:11434"
CHAT_MODEL = "gemma3"           # ensure: ollama pull gemma3
EMBED_MODEL = "embeddinggemma"  # ensure: ollama pull embeddinggemma
COLLECTION = "oil_gas_knowledge"

REQUEST_TIMEOUT_EMBED = 120
REQUEST_TIMEOUT_CHAT = 240


# -------------------------
# Ollama helpers (local)
# -------------------------
class OllamaConnectionError(RuntimeError):
    pass


class OllamaEndpointNotFound(RuntimeError):
    pass


def _post_json(url: str, payload: dict, timeout: int) -> dict:
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError as e:
        raise OllamaConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_BASE}. "
            f"Start it with `open -a Ollama` (GUI) or `ollama serve` (CLI).\n"
            f"Original error: {e}"
        )
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            raise OllamaEndpointNotFound(f"Ollama endpoint not found: {url}") from e
        raise RuntimeError(f"HTTP request failed: {e}") from e
    except Exception as e:
        raise RuntimeError(f"HTTP request failed: {e}")


def ollama_embed(texts: list[str]) -> list[list[float]]:
    """
    Embed text with Ollama.

    Newer Ollama versions expose /api/embed for batch inputs. Older versions
    expose /api/embeddings for one prompt at a time, so fall back to that when
    /api/embed is not available.
    """
    try:
        data = _post_json(
            f"{OLLAMA_BASE}/api/embed",
            {"model": EMBED_MODEL, "input": texts},
            timeout=REQUEST_TIMEOUT_EMBED,
        )
        return data["embeddings"]
    except OllamaEndpointNotFound:
        pass

    embeddings = []
    for text in texts:
        data = _post_json(
            f"{OLLAMA_BASE}/api/embeddings",
            {"model": EMBED_MODEL, "prompt": text},
            timeout=REQUEST_TIMEOUT_EMBED,
        )
        embeddings.append(data["embedding"])
    return embeddings


def ollama_chat_schema(system: str, payload: dict, schema: dict) -> dict:
    """
    Structured Outputs via Ollama: pass a JSON Schema under `format`.

    Newer Ollama versions expose /api/chat. Older versions expose /api/generate,
    so fall back to a single prompt when /api/chat is not available.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]

    try:
        data = _post_json(
            f"{OLLAMA_BASE}/api/chat",
            {
                "model": CHAT_MODEL,
                "messages": messages,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0},
            },
            timeout=REQUEST_TIMEOUT_CHAT,
        )
        content = data["message"]["content"]
    except OllamaEndpointNotFound:
        prompt = (
            f"{system}\n\n"
            "Return only valid JSON matching this JSON Schema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}\n\n"
            "Input payload:\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        data = _post_json(
            f"{OLLAMA_BASE}/api/generate",
            {
                "model": CHAT_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0},
            },
            timeout=REQUEST_TIMEOUT_CHAT,
        )
        content = data["response"]

    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Model returned non-JSON despite schema. Error: {e}\nContent:\n{content}")


# -------------------------
# Load local demo data
# -------------------------
def load_alarm() -> dict:
    p = DATA / "Demo_Alarm.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing input file: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def lookup_asset(asset_id: str) -> dict | None:
    p = DATA / "Asset_Register.csv"
    if not p.exists():
        return None

    lines = p.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return None

    headers = [h.strip() for h in lines[0].split(",")]
    for line in lines[1:]:
        cols = [c.strip() for c in line.split(",")]
        if len(cols) != len(headers):
            continue
        row = dict(zip(headers, cols))
        if row.get("asset_id") == asset_id:
            return row
    return None


def parse_templates() -> dict:
    """
    Parse Stakeholder_Templates.md to keep messaging governed.
    """
    p = DATA / "Stakeholder_Templates.md"
    if not p.exists():
        return {
            "sms_en": "Restart update for {area}: readiness checks are in progress and blockers are being cleared. Estimated ready-to-restart window: {eta}. Ref: {ticket_id}",
            "sms_hi": "{area} के लिए रीस्टार्ट अपडेट: तैयारी जांच जारी है और अवरोध हटाए जा रहे हैं। अनुमानित रीस्टार्ट तैयारी समय: {eta}. संदर्भ: {ticket_id}",
            "email_subject": "Plant Restart Readiness Update - {area} (Ref: {ticket_id})",
            "email_body": (
                "Dear Stakeholder,\n"
                "We are currently completing restart readiness checks for {area}. Operations, maintenance, and HSE teams are clearing the required actions before startup.\n"
                "Estimated ready-to-restart window: {eta}.\n"
                "We will share updates if any safety, permit, or equipment constraint changes the timeline.\n"
                "Regards,\nOperations Control"
            )
        }

    text = p.read_text(encoding="utf-8")

    def extract_block(heading: str) -> str | None:
        m = re.search(rf"##\s*{re.escape(heading)}\s*\n", text)
        if not m:
            return None
        rest = text[m.end():]
        out = []
        for ln in rest.splitlines():
            ln = ln.rstrip()
            if ln.strip().startswith("## "):
                break
            if not ln.strip():
                if out:
                    break
                continue
            if ln.strip().startswith("#"):
                break
            out.append(ln.strip())
        return "\n".join(out).strip() if out else None

    sms_en = extract_block("SMS - English")
    sms_hi = extract_block("SMS - Hindi")
    email_block = extract_block("Email - English") or ""

    subj = None
    body = None
    sm = re.search(r"Subject:\s*(.*)", email_block)
    if sm:
        subj = sm.group(1).strip()
    bm = re.search(r"Body:\s*(.*)", email_block, re.DOTALL)
    if bm:
        body = bm.group(1).strip()

    return {
        "sms_en": sms_en or "Restart update for {area}: readiness checks are in progress and blockers are being cleared. Estimated ready-to-restart window: {eta}. Ref: {ticket_id}",
        "sms_hi": sms_hi or "{area} के लिए रीस्टार्ट अपडेट: तैयारी जांच जारी है और अवरोध हटाए जा रहे हैं। अनुमानित रीस्टार्ट तैयारी समय: {eta}. संदर्भ: {ticket_id}",
        "email_subject": subj or "Plant Restart Readiness Update - {area} (Ref: {ticket_id})",
        "email_body": body or (
            "Dear Stakeholder,\n"
            "We are currently completing restart readiness checks for {area}. Operations, maintenance, and HSE teams are clearing the required actions before startup.\n"
            "Estimated ready-to-restart window: {eta}.\n"
            "We will share updates if any safety, permit, or equipment constraint changes the timeline.\n"
            "Regards,\nOperations Control"
        )
    }


def estimate_eta(alarm: dict) -> str:
    repeat = int(alarm.get("repeat_alarms", 0) or 0)
    impact = int(alarm.get("production_impact_boe_day", alarm.get("impact_customers", 0)) or 0)
    if repeat > 0 and impact >= 500:
        return "90–120 mins"
    if repeat > 0:
        return "60–90 mins"
    if impact >= 500:
        return "60–90 mins"
    return "30–60 mins"


def eta_hindi(eta: str) -> str:
    # Convert "mins" to Hindi; keep the numbers as-is
    return eta.replace("mins", "मिनट").replace("min", "मिनट")


def classify_severity(alarm: dict, critical_services_impacted: bool | None = None) -> str:
    impact = int(alarm.get("production_impact_boe_day", alarm.get("impact_customers", 0)) or 0)
    repeat = int(alarm.get("repeat_alarms", 0) or 0)
    window = int(alarm.get("window_minutes", 0) or 0)
    event = str(alarm.get("event", "") or "").lower()

    if critical_services_impacted is True or impact > 2000:
        return "SEV-1"

    repeated_within_30 = (repeat > 0 and (window == 0 or window <= 30))
    is_major_equipment_alarm = any(k in event for k in ["pipeline", "pressure", "leak", "compressor", "pump", "separator", "h2s", "gas", "restart", "startup"])

    if (500 <= impact <= 2000) or repeated_within_30 or is_major_equipment_alarm:
        return "SEV-2"

    if impact < 500 and repeat == 0:
        return "SEV-3"

    return "SEV-4"


def severity_to_priority(sev: str) -> str:
    return {"SEV-1": "P1", "SEV-2": "P2"}.get(sev, "P3")


def extract_crew(notes: str) -> str | None:
    m = re.search(r"(Team-\d+)", notes or "", re.IGNORECASE)
    return m.group(1) if m else None


# -------------------------
# Retrieval (Chroma)
# -------------------------
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    col = client.get_collection(COLLECTION)
    return col


def sanity_check_chroma(col) -> None:
    try:
        cnt = col.count()
    except Exception as e:
        raise RuntimeError(f"Chroma collection error: {e}")

    if cnt == 0:
        raise RuntimeError(
            f"Chroma collection '{COLLECTION}' has 0 documents at {DB_PATH}.\n"
            f"Fix: run `python src/ingest.py` from the offline-outage-agent folder, then rerun the agent."
        )


def _query_chroma(col, query: str, where: dict, n: int) -> list[dict]:
    q_emb = ollama_embed([query])[0]
    res = col.query(
        query_embeddings=[q_emb],
        n_results=n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0] or []
    metas = res.get("metadatas", [[]])[0] or []
    dists = res.get("distances", [[]])[0] or []

    items = []
    for doc, meta, dist in zip(docs, metas, dists):
        items.append({"text": doc, "meta": meta, "distance": dist})
    return items


def retrieve_context(query: str, k: int = 5) -> list[dict]:
    """
    Category-aware retrieval to guarantee we always pull:
    - SOP snippets (governed runbook)
    - Stakeholder templates (approved messaging)
    - Similar incidents (experience memory)
    - Asset metadata (reference)
    """
    col = get_collection()
    sanity_check_chroma(col)

    # Make the query more "retrieval-friendly" for SOP/templates
    sop_query = query + " restart readiness startup checklist safety isolation permit work order guidance"
    tmpl_query = query + " stakeholder communication restart update SMS email template approved wording avoid technical terms"

    # Retrieve per category (tune counts if you want)
    sop_items = _query_chroma(col, sop_query, {"type": "sop"}, n=2)
    tmpl_items = _query_chroma(col, tmpl_query, {"type": "templates"}, n=1)
    inc_items = _query_chroma(col, query, {"type": "incident"}, n=2)
    asset_items = _query_chroma(col, query, {"type": "asset"}, n=2)

    # Merge in an order that reads well for the LLM context:
    merged = sop_items + tmpl_items + inc_items + asset_items

    # De-duplicate (same source/type/chunk)
    seen = set()
    deduped = []
    for x in merged:
        key = (x["meta"].get("type"), x["meta"].get("source"), x["text"][:80])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(x)

    if not deduped:
        raise RuntimeError(
            "Retrieved 0 context items from Chroma. "
            "Run `python src/ingest.py` and try again."
        )

    return deduped


# -------------------------
# LLM: generate operational artifacts (parts)
# -------------------------
def _llm_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["reasoning_short", "recommended_actions", "job_type", "short_description", "safety_notes", "assumptions"],
        "properties": {
            "reasoning_short": {"type": "string"},
            "recommended_actions": {"type": "array", "items": {"type": "string"}, "minItems": 4},
            "job_type": {"type": "string"},
            "short_description": {"type": "string"},
            "safety_notes": {"type": "array", "items": {"type": "string"}, "minItems": 2},
            "assumptions": {"type": "array", "items": {"type": "string"}},
        },
    }


def generate_llm_parts(alarm: dict, asset: dict | None, ctx_items: list[dict], severity: str) -> dict:
    context_block = "\n\n---\n\n".join(
        [f"SOURCE({i+1}) [{x['meta'].get('type')}:{x['meta'].get('source')}]\n{x['text']}" for i, x in enumerate(ctx_items)]
    )

    system = (
        "You are an on-prem oil and gas plant restart readiness agent.\n"
        "Use ONLY the provided context excerpts and alarm details.\n"
        "Return ONLY valid JSON that matches the JSON Schema.\n"
        "No prose outside JSON."
    )

    prompt = {
        "alarm": alarm,
        "asset": asset,
        "fixed_severity": severity,
        "context_excerpts": context_block,
        "rules": [
            "Follow SOP restart readiness steps and safety rules from context.",
            "If open blockers exist, include dispatch + restart restriction pending clearance.",
            "Include SCADA/PI historian validation as an explicit step.",
            "Use ERP work order guidance from context where possible.",
            "Keep actions operational and concise (bullet-like).",
        ],
        "json_schema": _llm_schema(),
    }

    return ollama_chat_schema(system, prompt, _llm_schema())


def enforce_actions(alarm: dict, actions: list[str]) -> list[str]:
    """
    Make the action list stage-safe and oil-and-gas-real by ensuring key steps exist.
    """
    notes = str(alarm.get("notes", "") or "")
    crew = extract_crew(notes)
    req = []

    def has(substr: str) -> bool:
        s = " ".join(actions).lower()
        return substr.lower() in s

    # Always include control-room validation
    if not has("scada") and not has("historian"):
        req.append("Validate restart blocker status in SCADA/PI historian and confirm affected asset train.")

    # Dispatch crew if blockers remain open
    if int(alarm.get("repeat_alarms", 0) or 0) > 0 and not has("dispatch"):
        req.append(f"Dispatch maintenance crew{(' ' + crew) if crew else ''} to clear the restart blocker.")

    # Restrict startup changes until clearance for open blockers
    if int(alarm.get("repeat_alarms", 0) or 0) > 0 and not has("restrict"):
        req.append("Restrict restart, bypass, or ramp-up changes until permit, gas test, and HSE clearance are confirmed (per SOP).")

    # Work order creation
    if not has("work order") and not has("erp"):
        req.append("Create/confirm ERP/EAM work order with correct priority and attach the restart readiness ticket reference.")

    # Stakeholder update
    if not has("stakeholder") and not has("sms"):
        req.append("Send initial stakeholder restart update using approved template and schedule the next update if blockers or ETA change.")

    # Merge while preserving original LLM actions
    merged = req + [a.strip() for a in actions if a and a.strip()]
    # Remove duplicates (case-insensitive)
    seen = set()
    final = []
    for a in merged:
        key = a.lower()
        if key in seen:
            continue
        seen.add(key)
        final.append(a)
    return final


def enforce_job_type(alarm: dict, job_type: str) -> str:
    event = str(alarm.get("event", "") or "").lower()
    repeat = int(alarm.get("repeat_alarms", 0) or 0)
    if "restart" in event or "startup" in event:
        return "Plant Restart Readiness Clearance"
    if "pressure" in event or "pipeline" in event or "leak" in event:
        return "Pipeline Integrity Investigation"
    if "pump" in event or "compressor" in event:
        return "Rotating Equipment Alarm Investigation"
    return job_type or "Restart Readiness Investigation"


def enforce_safety_notes(notes: list[str]) -> list[str]:
    merged = [n.strip() for n in (notes or []) if n and n.strip()]
    must = [
        "Confirm process isolation and depressurization before field work.",
        "Apply Lockout/Tagout (LOTO) procedures as required.",
    ]
    # Ensure must-haves exist
    text = " ".join(merged).lower()
    for m in must:
        if m.lower() not in text:
            merged.insert(0, m)
            text = " ".join(merged).lower()
    # Deduplicate
    seen = set()
    final = []
    for n in merged:
        k = n.lower()
        if k in seen:
            continue
        seen.add(k)
        final.append(n)
    return final


def assemble_final_output(alarm: dict, asset: dict | None, retrieved: list[dict], llm_parts: dict, severity: str, eta: str) -> dict:
    area = (asset or {}).get("area") or alarm.get("area") or alarm.get("site") or "your area"
    templates = parse_templates()

    sms_en = templates["sms_en"].format(area=area, eta=eta, ticket_id=alarm.get("ticket_id"))
    sms_hi = templates["sms_hi"].format(area=area, eta=eta_hindi(eta), ticket_id=alarm.get("ticket_id"))

    email_subject = templates["email_subject"].format(area=area, ticket_id=alarm.get("ticket_id"))
    email_body = templates["email_body"].format(area=area, eta=eta, ticket_id=alarm.get("ticket_id"))

    priority = severity_to_priority(severity)

    # Audit sources from retrieval + direct local files used
    seen = set()
    sources_used = []
    for x in retrieved:
        src = str(x["meta"].get("source"))
        typ = str(x["meta"].get("type"))
        if (src, typ) in seen:
            continue
        seen.add((src, typ))
        sources_used.append({"source": src, "type": typ})

    # Include the files we read directly (templates/asset register/demo alarm)
    for src, typ in [
        ("Demo_Alarm.json", "event"),
        ("Stakeholder_Templates.md", "templates"),
        ("Asset_Register.csv", "asset_reference"),
    ]:
        if (src, typ) not in seen:
            sources_used.append({"source": src, "type": typ})
            seen.add((src, typ))

    actions = enforce_actions(alarm, llm_parts.get("recommended_actions", []))
    job_type = enforce_job_type(alarm, llm_parts.get("job_type", ""))
    safety_notes = enforce_safety_notes(llm_parts.get("safety_notes", []))

    assumptions = llm_parts.get("assumptions") or []
    notes = str(alarm.get("notes", "") or "").lower()
    if "unknown" in notes and not any(("hse" in a.lower() or "critical" in a.lower()) for a in assumptions):
        assumptions.append("HSE impact is unknown (not confirmed in input).")

    return {
        "incident_summary": {
            "ticket_id": alarm.get("ticket_id", ""),
            "site": alarm.get("site", ""),
            "asset_id": alarm.get("asset_id", ""),
            "event": alarm.get("event", ""),
            "severity": severity,
            "reasoning_short": llm_parts.get("reasoning_short", ""),
        },
        "recommended_actions": actions,
        "erp_work_order": {
            "priority": priority,
            "job_type": job_type,
            "asset_id": alarm.get("asset_id", ""),
            "site": alarm.get("site", ""),
            "short_description": llm_parts.get("short_description", ""),
            "safety_notes": safety_notes,
            "references": [alarm.get("ticket_id", "")],
        },
        "stakeholder_messages": {
            "sms_en": sms_en,
            "sms_hi": sms_hi,
            "email_en_subject": email_subject,
            "email_en_body": email_body,
        },
        "audit": {
            "sources_used": sources_used,
            "assumptions": assumptions,
        },
    }


def save_audit(run_id: str, alarm: dict, retrieved: list[dict], output: dict):
    payload = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "alarm": alarm,
        "retrieved_sources": [
            {"type": x["meta"].get("type"), "source": x["meta"].get("source"), "distance": x["distance"]}
            for x in retrieved
        ],
        "output": output,
    }
    (OUT / f"audit_{run_id}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    alarm = load_alarm()
    run_id = str(uuid.uuid4())[:8]

    print(Panel.fit(
        f"[bold]Offline Plant Restart Readiness Agent[/bold]\nRun ID: {run_id}\nTicket: {alarm.get('ticket_id')}",
        title="Demo"
    ))

    asset = lookup_asset(str(alarm.get("asset_id", "")))
    severity = classify_severity(alarm, critical_services_impacted=None)
    eta = estimate_eta(alarm)

    query = (
        f"{alarm.get('site')} {alarm.get('asset_id')} {alarm.get('event')} "
        f"repeat={alarm.get('repeat_alarms')} window={alarm.get('window_minutes')} impact={alarm.get('production_impact_boe_day', alarm.get('impact_customers'))}"
    )
    retrieved = retrieve_context(query, k=5)

    llm_parts = generate_llm_parts(alarm, asset, retrieved, severity)
    output = assemble_final_output(alarm, asset, retrieved, llm_parts, severity, eta)
    save_audit(run_id, alarm, retrieved, output)

    print(Panel.fit(json.dumps(output, indent=2, ensure_ascii=False), title="Final Output (Structured JSON)"))
    print(f"✅ Audit saved to outputs/audit_{run_id}.json")


if __name__ == "__main__":
    main()
