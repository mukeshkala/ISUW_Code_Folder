from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import requests

# Ensure project root is on path so "src.agent" imports work
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import (  # noqa: E402
    retrieve_context,
    classify_severity,
    estimate_eta,
    lookup_asset,
    generate_llm_parts,
    assemble_final_output,
    save_audit,
)

DATA = ROOT / "data"


def load_default_alarm() -> dict:
    p = DATA / "Demo_Alarm.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "ticket_id": "OG-DEMO-0001",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "site": "Central Processing Facility Bravo",
        "asset_id": "CPF-BRAVO-CMP-02",
        "event": "Compressor train restart hold",
        "repeat_alarms": 2,
        "window_minutes": 10,
        "production_impact_boe_day": 450,
        "notes": "Maintenance Team-3 is nearby. Permit status is unknown; pre-startup gas test not yet confirmed.",
    }


def check_ollama(base_url: str = "http://localhost:11434") -> tuple[bool, str]:
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=2)
        if r.status_code == 200:
            return True, "Healthy"
        return False, f"HTTP {r.status_code}"
    except Exception:
        return False, "Not reachable"


def as_int(x, default=0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def kpi_card(label: str, value: str, sub: str | None = None):
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    st.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, subtitle: str | None = None):
    st.markdown(f"<div class='section-title'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='section-subtitle'>{subtitle}</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="Agentic Plant Restart Readiness",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # --- Minimal, professional CSS ---
    st.markdown(
    """
    <style>
      /* Give enough space under Streamlit’s top header so page title isn't cropped */
      div[data-testid="stAppViewContainer"] .main .block-container {
        padding-top: 3.75rem;
        padding-bottom: 2.5rem;
      }
      header[data-testid="stHeader"] { visibility: hidden; height: 0; }
div[data-testid="stToolbar"] { visibility: hidden; height: 0; }

      /* Titles */
      .page-title { font-size: 1.55rem; font-weight: 650; margin-bottom: .15rem; letter-spacing: 0; }
      .page-subtitle {
        color: rgba(250,250,250,0.65);
        font-size: 0.94rem;
        line-height: 1.45;
        margin-bottom: 1.1rem;
        max-width: 980px;
      }

      @media (prefers-color-scheme: light) {
        .page-subtitle { color: rgba(20,20,20,0.65); }
      }

      /* KPI cards */
      .kpi {
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 8px;
        padding: 14px 16px;
        background: rgba(255,255,255,0.03);
        min-height: 106px;
        overflow: hidden;
      }
      @media (prefers-color-scheme: light) {
        .kpi { border: 1px solid rgba(0,0,0,0.08); background: rgba(0,0,0,0.02); }
      }
      .kpi-label { font-size: 0.78rem; opacity: .72; margin-bottom: 6px; }
      .kpi-value {
        font-size: 1.08rem;
        font-weight: 650;
        line-height: 1.2;
        overflow-wrap: anywhere;
      }
      .kpi-sub { margin-top: 7px; font-size: 0.78rem; opacity: .70; overflow-wrap: anywhere; }

      .command-title { font-size: 1rem; font-weight: 650; margin-bottom: .15rem; }
      .command-copy { font-size: .88rem; opacity: .72; line-height: 1.35; }
      div[data-testid="stButton"] > button {
        min-height: 42px;
        border-radius: 8px;
        font-weight: 600;
      }

      /* Section headers */
      .section-title { font-size: 1.1rem; font-weight: 650; margin-top: .4rem; }
      .section-subtitle { font-size: 0.9rem; opacity: .7; margin-bottom: .6rem; }

      .stDataFrame { border-radius: 12px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)
    # Header
    st.markdown("<div class='page-title'>Agentic Plant Restart Readiness</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>How agents help bring the plant online faster by checking procedures, asset history, safety constraints, work orders, and stakeholder updates in one governed workflow.</div>",
        unsafe_allow_html=True,
    )

    # Sidebar (intake + status)
    st.sidebar.markdown("### Restart Readiness Intake")
    default_alarm = load_default_alarm()

    ticket_id = st.sidebar.text_input("Ticket ID", value=default_alarm.get("ticket_id", ""))
    timestamp = st.sidebar.text_input("Timestamp", value=default_alarm.get("timestamp", ""))
    site = st.sidebar.text_input("Facility / Site", value=default_alarm.get("site", "Central Processing Facility Bravo"))
    asset_id = st.sidebar.text_input("Asset ID", value=default_alarm.get("asset_id", ""))
    event = st.sidebar.text_input("Event", value=default_alarm.get("event", "Compressor train restart hold"))
    repeat_alarms = st.sidebar.number_input("Open readiness blockers", min_value=0, max_value=20, value=as_int(default_alarm.get("repeat_alarms", 0)))
    window_minutes = st.sidebar.number_input("Window (minutes)", min_value=0, max_value=120, value=as_int(default_alarm.get("window_minutes", 0)))
    production_impact = st.sidebar.number_input(
        "Production impact (BOE/day)",
        min_value=0,
        max_value=1000000,
        value=as_int(default_alarm.get("production_impact_boe_day", default_alarm.get("impact_customers", 0))),
    )
    notes = st.sidebar.text_area("Operator notes", value=default_alarm.get("notes", ""), height=120)

    critical_services_impacted = st.sidebar.selectbox(
        "HSE or critical operations impacted",
        options=["Unknown", "No", "Yes"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### System Status")

    ollama_ok, ollama_status = check_ollama()
    st.sidebar.write(f"Ollama: **{ollama_status}**")

    st.sidebar.write(f"Vector DB: **{(ROOT / 'chroma_db').exists()}**")
    st.sidebar.write(f"Documents: **{(ROOT / 'data').exists()}**")

    st.sidebar.markdown("---")
    st.sidebar.caption("Use the main page action panel to run the readiness agent.")

    # Build alarm dict
    alarm = {
        "ticket_id": ticket_id.strip(),
        "timestamp": timestamp.strip(),
        "site": site.strip(),
        "asset_id": asset_id.strip(),
        "event": event.strip(),
        "repeat_alarms": int(repeat_alarms),
        "window_minutes": int(window_minutes),
        "production_impact_boe_day": int(production_impact),
        "notes": notes.strip(),
    }

    # Deterministic labels (shown even before running)
    crit_flag = None
    if critical_services_impacted == "Yes":
        crit_flag = True
    elif critical_services_impacted == "No":
        crit_flag = False

    severity = classify_severity(alarm, critical_services_impacted=crit_flag)
    eta = estimate_eta(alarm)
    priority = {"SEV-1": "P1", "SEV-2": "P2"}.get(severity, "P3")

    # KPI strip
    k1, k2, k3, k4, k5 = st.columns([1.2, 1.1, 1.1, 1.0, 1.2])
    with k1:
        kpi_card("Location", alarm["site"] or "-", f"Asset: {alarm['asset_id'] or '-'}")
    with k2:
        kpi_card("Restart blocker", alarm["event"] or "-", f"Open blockers: {alarm['repeat_alarms']} in {alarm['window_minutes']}m")
    with k3:
        kpi_card("Impact", str(alarm["production_impact_boe_day"]), "BOE/day at risk")
    with k4:
        kpi_card("Severity", severity, f"Priority: {priority}")
    with k5:
        kpi_card("Ready-to-restart window", eta, "Heuristic for demo")

    with st.container(border=True):
        action_copy, action_button = st.columns([2.7, 1], vertical_alignment="center")
        with action_copy:
            st.markdown(
                "<div class='command-title'>Generate restart readiness package</div>"
                "<div class='command-copy'>Runs retrieval, readiness validation, action drafting, stakeholder messaging, and audit trace generation.</div>",
                unsafe_allow_html=True,
            )
        with action_button:
            run_main_btn = st.button("Run readiness agent", type="primary", use_container_width=True)

    st.markdown("---")

    # Session state
    if "last_run" not in st.session_state:
        st.session_state.last_run = None

    # Execute agent
    if run_main_btn:
        if not ollama_ok:
            st.error("Ollama is not reachable on localhost. Start it and retry (e.g., `open -a Ollama`).")
        else:
            with st.spinner("Running workflow: retrieve → validate readiness → draft actions → audit..."):
                run_id = str(uuid.uuid4())[:8]
                asset = lookup_asset(alarm.get("asset_id", ""))

                query = (
                    f"{alarm.get('site')} {alarm.get('asset_id')} {alarm.get('event')} "
                    f"repeat={alarm.get('repeat_alarms')} window={alarm.get('window_minutes')} impact={alarm.get('production_impact_boe_day')}"
                )
                retrieved = retrieve_context(query, k=5)
                llm_parts = generate_llm_parts(alarm, asset, retrieved, severity)
                output = assemble_final_output(alarm, asset, retrieved, llm_parts, severity, eta)

                save_audit(run_id, alarm, retrieved, output)

                st.session_state.last_run = {
                    "run_id": run_id,
                    "alarm": alarm,
                    "asset": asset,
                    "retrieved": retrieved,
                    "output": output,
                    "saved_path": str((ROOT / "outputs" / f"audit_{run_id}.json").resolve()),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                }

    run = st.session_state.last_run

    tabs = st.tabs([
        "Restart summary",
        "Work order draft",
        "Stakeholder communications",
        "Audit & traceability",
        "Raw JSON",
    ])

    # Tab 1
    with tabs[0]:
        section_title("Restart summary", "Decision and next steps to bring the plant online faster, grounded in internal operating sources.")
        if not run:
            st.info("Run the readiness agent to generate a restart package.")
        else:
            out = run["output"]
            left, right = st.columns([1.35, 1])

            with left:
                st.markdown("**Readiness summary**")
                st.json(out.get("incident_summary", {}))

                st.markdown("**Recommended actions**")
                actions = out.get("recommended_actions", [])
                for i, a in enumerate(actions, 1):
                    st.write(f"{i}. {a}")

            with right:
                st.markdown("**Run details**")
                st.write(f"Run ID: `{run['run_id']}`")
                st.write(f"Timestamp: `{run['timestamp']}`")
                st.write(f"Audit file: `{run['saved_path']}`")

                st.download_button(
                    "Download response JSON",
                    data=json.dumps(out, indent=2, ensure_ascii=False),
                    file_name=f"agent_output_{run['run_id']}.json",
                    mime="application/json",
                    use_container_width=True,
                )

    # Tab 2
    with tabs[1]:
        section_title("ERP work order draft", "Structured output that can be sent to ERP/EAM via secure API.")
        if not run:
            st.info("Run the agent to generate the work order draft.")
        else:
            st.json(run["output"].get("erp_work_order", {}))

    # Tab 3
    with tabs[2]:
        section_title("Stakeholder communications", "Generated using approved templates. Multi-language support shown.")
        if not run:
            st.info("Run the agent to generate communications.")
        else:
            msgs = run["output"].get("stakeholder_messages", {})
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**SMS (English)**")
                st.code(msgs.get("sms_en", ""), language="text")
                st.markdown("**Email subject**")
                st.code(msgs.get("email_en_subject", ""), language="text")
                st.markdown("**Email body**")
                st.code(msgs.get("email_en_body", ""), language="text")
            with c2:
                st.markdown("**SMS (Hindi)**")
                st.code(msgs.get("sms_hi", ""), language="text")

    # Tab 4
    with tabs[3]:
        section_title("Audit & traceability", "Evidence of grounding and explicit assumptions.")
        if not run:
            st.info("Run the agent to view traceability.")
        else:
            audit = run["output"].get("audit", {})
            sources = audit.get("sources_used", [])
            assumptions = audit.get("assumptions", [])

            st.markdown("**Sources used**")
            if sources:
                st.dataframe(pd.DataFrame(sources), use_container_width=True, hide_index=True)
            else:
                st.write("No sources recorded.")

            st.markdown("**Assumptions**")
            if assumptions:
                for a in assumptions:
                    st.write(f"- {a}")
            else:
                st.write("- None")

            st.markdown("**Retrieved context (top matches)**")
            retrieved = run.get("retrieved", [])
            rows = [{
                "type": x["meta"].get("type"),
                "source": x["meta"].get("source"),
                "distance": float(x.get("distance", 0)),
            } for x in retrieved]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Tab 5
    with tabs[4]:
        section_title("Raw JSON", "For technical review and integration discussions.")
        if not run:
            st.info("Run the agent to view raw JSON.")
        else:
            st.code(json.dumps(run["output"], indent=2, ensure_ascii=False), language="json")


if __name__ == "__main__":
    main()
