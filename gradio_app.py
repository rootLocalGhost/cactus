"""
Needle 3 & Whistle — Comprehensive Interactive Gradio Web UI
Covers:
  1. Agent & Tool Calling Playground (Complete, Run, Strict Grounding, Multi-turn)
  2. Built-in Environments & Acceptance Benchmark Suites
  3. Structured Extraction (Typed schemas & Hallucination Prevention)
  4. Whistle Speech-to-Text & End-to-End Voice-to-Tool Calling
  5. Text Embeddings & Semantic Tool Routing
  6. Model Manager, Platform Explorer & Fine-Tuning Hub
"""

import json
import os
import sys
import queue
import tempfile
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import gradio as gr
import soxr

try:
    import sounddevice
except ImportError:
    sounddevice = None

# Ensure cactus-needle is importable
import needle
from needle.agent.whistle import Whistle, LANGUAGES, SAMPLE_RATE, _samples, _options
from needle.environments import (
    smart_home,
    media_player,
    productivity,
    wearable,
    kitchen_appliance,
    data_capture,
)
from needle.environments._harness import run_tests, _key
from needle.platform import Platform, PlatformError
from needle.agent import fetch

# Preset Environments mapping
ENVIRONMENTS = {
    "Smart Home": smart_home,
    "Media Player": media_player,
    "Productivity": productivity,
    "Wearable": wearable,
    "Kitchen Appliance": kitchen_appliance,
    "Data Capture": data_capture,
}

# Default tool schemas for playground
DEFAULT_TOOLS = [
    {
        "name": "set_lights",
        "description": "Turn a room's lights on/off and set brightness percentage",
        "parameters": {
            "type": "object",
            "properties": {
                "room": {"type": "string", "description": "The room name, e.g. living room, kitchen"},
                "on": {"type": "boolean", "description": "True to turn on, False to turn off"},
                "brightness": {"type": "integer", "minimum": 0, "maximum": 100, "description": "Brightness percentage from 0 to 100"},
            },
            "required": ["room", "on"],
        },
    },
    {
        "name": "set_thermostat",
        "description": "Set the target thermostat temperature in Celsius and operation mode",
        "parameters": {
            "type": "object",
            "properties": {
                "temperature": {"type": "integer", "description": "Target temperature in Celsius"},
                "mode": {"type": "string", "enum": ["heat", "cool", "auto", "off"], "description": "HVAC mode"},
            },
            "required": ["temperature"],
        },
    },
    {
        "name": "send_money",
        "description": "Transfer funds to a specified recipient handle with an optional note",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient name or account handle"},
                "amount": {"type": "number", "minimum": 0.01, "maximum": 10000.0, "description": "Payment amount"},
                "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"], "default": "USD"},
                "note": {"type": "string", "description": "Optional payment note"},
            },
            "required": ["to", "amount"],
        },
    },
    {
        "name": "play_music",
        "description": "Play a song, playlist, or artist on an audio speaker",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Track title, album or artist name"},
                "speaker": {"type": "string", "description": "Speaker name, e.g. kitchen speaker, study"},
                "shuffle": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "create_calendar_event",
        "description": "Schedule a calendar event with date, time, and attendees",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Title or summary of the meeting"},
                "date": {"type": "string", "format": "date", "description": "Date in YYYY-MM-DD"},
                "time": {"type": "string", "description": "Start time, e.g. 14:30"},
                "attendees": {"type": "array", "items": {"type": "string"}, "description": "List of attendee names"},
            },
            "required": ["title", "date"],
        },
    },
]

# Preset extraction schemas & texts
EXTRACTION_TEMPLATES = {
    "Invoice / Receipt": {
        "text": "Invoice #INV-2026-904 from Apex Software Labs dated 2026-10-08.\nBilled to Acme Corp for Cloud Hosting ($850.00) and Database Backup ($150.00).\nTax: $75.00.\nTotal Due: $1075.00 USD. Payment terms: Net 30.",
        "schema": {
            "name": "InvoiceRecord",
            "description": "Structured invoice data",
            "parameters": {
                "type": "object",
                "properties": {
                    "invoice_number": {"type": "string"},
                    "vendor": {"type": "string"},
                    "customer": {"type": "string"},
                    "date": {"type": "string", "format": "date"},
                    "total_amount": {"type": "number"},
                    "currency": {"type": "string", "enum": ["USD", "EUR", "GBP"]},
                },
                "required": ["invoice_number", "vendor", "total_amount"],
            },
        },
    },
    "Flight Booking": {
        "text": "Your flight with Lufthansa LH-452 from Frankfurt (FRA) to Los Angeles (LAX) is confirmed for 2026-11-12 at 10:45 AM. Passenger: Dr. Jane Doe. Seat: 14A (Business Class). Booking ref: LH89XQ.",
        "schema": {
            "name": "FlightBooking",
            "description": "Airline booking confirmation details",
            "parameters": {
                "type": "object",
                "properties": {
                    "airline": {"type": "string"},
                    "flight_number": {"type": "string"},
                    "passenger": {"type": "string"},
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "departure_date": {"type": "string", "format": "date"},
                    "seat": {"type": "string"},
                    "travel_class": {"type": "string", "enum": ["Economy", "Premium Economy", "Business", "First"]},
                },
                "required": ["flight_number", "origin", "destination", "departure_date"],
            },
        },
    },
    "Medical Appointment": {
        "text": "Patient Robert Miller has scheduled a Consultation appointment with Dr. Sarah Jenkins in Neurology on 2026-10-22 at 09:15 AM at Downtown Medical Clinic. Reason: persistent migraine follow-up.",
        "schema": {
            "name": "MedicalAppointment",
            "description": "Medical clinic appointment record",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_name": {"type": "string"},
                    "doctor_name": {"type": "string"},
                    "department": {"type": "string"},
                    "appointment_date": {"type": "string", "format": "date"},
                    "time": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["patient_name", "doctor_name", "appointment_date"],
            },
        },
    },
    "Customer Support Ticket": {
        "text": "Ticket #TCK-4819 submitted by user Elena Rostova (elena@example.com). Priority: high. Category: billing. Subject: Erroneous duplicate subscription charge on credit card.",
        "schema": {
            "name": "SupportTicket",
            "description": "Customer support issue classification and data",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                    "user_name": {"type": "string"},
                    "email": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                    "category": {"type": "string", "enum": ["billing", "technical", "account", "feature"]},
                    "subject": {"type": "string"},
                },
                "required": ["ticket_id", "email", "priority", "category"],
            },
        },
    },
}

# Custom CSS for modern styling
CUSTOM_CSS = """
:root {
    --primary-color: #10B981;
    --primary-hover: #059669;
}
.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
}
.needle-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0F2A1E 100%);
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 20px;
    border: 1px solid rgba(16, 185, 129, 0.25);
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3), 0 8px 10px -6px rgba(0, 0, 0, 0.2);
}
.needle-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-right: 8px;
}
.badge-model {
    background-color: rgba(16, 185, 129, 0.2);
    color: #34D399;
    border: 1px solid #10B981;
}
.badge-speech {
    background-color: rgba(6, 182, 212, 0.2);
    color: #22D3EE;
    border: 1px solid #06B6D4;
}
.badge-engine {
    background-color: rgba(139, 92, 246, 0.2);
    color: #A78BFA;
    border: 1px solid #8B5CF6;
}
.metric-box {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 14px;
    text-align: center;
}
.metric-title {
    font-size: 0.75rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 4px;
}
.metric-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: #F8FAFC;
}
.confidence-high {
    color: #10B981 !important;
}
.confidence-mid {
    color: #F59E0B !important;
}
.confidence-low {
    color: #EF4444 !important;
}
.json-box {
    font-family: 'Consolas', 'Monaco', 'Courier New', monospace !important;
}
.live-stream-box {
    background: radial-gradient(circle at top left, #1e293b, #0f172a);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    margin-bottom: 12px;
}
.live-pulse-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background-color: #ef4444;
    animation: livePulse 1.4s infinite;
    margin-right: 6px;
    vertical-align: middle;
}
@keyframes livePulse {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
    70% { transform: scale(1.15); box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
}
.live-speech-card {
    min-height: 85px;
    padding: 14px 18px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 10px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.live-committed-text {
    color: #f8fafc;
    font-size: 1.25rem;
    font-weight: 500;
    line-height: 1.5;
}
.live-pending-text {
    color: #38bdf8;
    font-size: 1.25rem;
    font-style: italic;
    background: rgba(56, 189, 248, 0.15);
    padding: 2px 8px;
    border-radius: 4px;
    border-bottom: 2px dashed rgba(56, 189, 248, 0.6);
    margin-left: 4px;
    animation: blinkGlow 2s infinite ease-in-out;
}
@keyframes blinkGlow {
    0%, 100% { opacity: 0.95; }
    50% { opacity: 0.65; }
}
.live-status-active {
    color: #34d399 !important;
    font-weight: 600;
}
.live-status-idle {
    color: #94a3b8 !important;
}
"""

# Global agent caches (thread-safe lock)
import threading
_agent_lock = threading.RLock()
_current_agent = None
_current_tools_str = None
_current_system_str = None
_whistle_instance = None


def get_whistle():
    global _whistle_instance
    with _agent_lock:
        if _whistle_instance is None:
            _whistle_instance = Whistle()
        return _whistle_instance


def get_or_create_agent(tools_json_str, system_facts, auto_date=True, generation=3):
    global _current_agent, _current_tools_str, _current_system_str
    with _agent_lock:
        tools_key = tools_json_str.strip()
        system_key = (system_facts or "").strip()
        if (_current_agent is None or 
            tools_key != _current_tools_str or 
            system_key != _current_system_str):
            if _current_agent is not None:
                try:
                    _current_agent.close()
                except Exception:
                    pass
            _current_agent = needle.Needle(
                tools=tools_key,
                system=system_key,
                auto_date=auto_date,
                generation=generation,
            )
            _current_tools_str = tools_key
            _current_system_str = system_key
        return _current_agent


def format_confidence_html(score):
    if score is None:
        return "<span style='color: #94A3B8; font-weight:600;'>Uncalibrated / None</span>"
    pct = round(score * 100, 1)
    if score >= 0.70:
        cls = "confidence-high"
        action = "🟢 High Confidence (Act Directly)"
    elif score >= 0.10:
        cls = "confidence-mid"
        action = "🟡 Medium Confidence (Ask Confirmation)"
    else:
        cls = "confidence-low"
        action = "🔴 Low / Withheld (Refuse Request)"
    return f"""
    <div style="display:flex; align-items:center; gap:12px;">
        <span class="{cls}" style="font-size:1.6rem; font-weight:800;">{pct}%</span>
        <span style="font-size:0.9rem; color:#CBD5E1;">{action}</span>
    </div>
    """


# ==========================================
# Tab 1: Agent & Tool Calling Playground
# ==========================================
def playground_run(
    query,
    tools_json,
    system_facts,
    auto_date,
    exec_mode,
    strict_mode,
    history_state
):
    if not query.strip():
        return (
            "⚠️ Please enter a query.",
            "",
            "0.0%",
            "0.0",
            "0.0",
            "0.0 MB",
            {},
            [],
            history_state,
        )

    try:
        agent = get_or_create_agent(tools_json, system_facts, auto_date=auto_date)
    except Exception as exc:
        return (
            f"❌ Error initializing Needle agent: {exc}",
            "",
            "0.0%",
            "0.0",
            "0.0",
            "0.0 MB",
            {},
            [],
            history_state,
        )

    try:
        if exec_mode == "Agentic Loop (agent.run)":
            # In run mode, Needle executes tools and completes the loop
            res = agent.run(query, strict=strict_mode)
        else:
            # In complete mode, single turn model planning
            res = agent.complete(query)

        conf = res.get("confidence")
        conf_html = format_confidence_html(conf)
        reasoning = res.get("reasoning") or "No derivation reasoning generated."
        prefill = f"{res.get('prefill_tps', 0.0):.1f}"
        decode = f"{res.get('decode_tps', 0.0):.1f}"
        ram = f"{res.get('peak_ram_mb', 0.0):.1f} MB"
        
        calls = res.get("function_calls") or []
        suppressed = res.get("suppressed_calls") or []
        results = res.get("results") or []
        validation = res.get("validation") or {}

        # Build output message
        status_lines = []
        if res.get("type") == "call" and calls:
            status_lines.append(f"✅ Generated {len(calls)} tool call(s)")
        elif res.get("type") == "call" and not calls:
            status_lines.append("🛑 Refusal: off-topic or no matching tool found for this query.")
        else:
            status_lines.append(f"ℹ️ Response type: {res.get('type')}")

        if suppressed:
            status_lines.append(f"⚠️ {len(suppressed)} call(s) withheld below confidence floor (0.10) or grounding gate.")

        ungrounded = validation.get("ungrounded") or []
        if ungrounded:
            status_lines.append(f"⚠️ Ungrounded field warning: {', '.join(ungrounded)}")
        if validation.get("negation"):
            status_lines.append("⚠️ Negation detected in request.")

        status_text = "\n".join(status_lines)

        # Update history
        history_state = history_state or []
        history_state.append({
            "query": query,
            "calls": calls,
            "reasoning": reasoning,
            "confidence": conf,
            "results": results,
            "time": datetime.now().strftime("%H:%M:%S")
        })

        return (
            status_text,
            reasoning,
            conf_html,
            prefill,
            decode,
            ram,
            res,
            results,
            history_state,
        )
    except Exception as exc:
        return (
            f"❌ Execution Error: {exc}",
            str(exc),
            format_confidence_html(0.0),
            "0.0",
            "0.0",
            "0.0 MB",
            {"error": str(exc)},
            [],
            history_state,
        )


def playground_reset():
    global _current_agent
    with _agent_lock:
        if _current_agent is not None:
            try:
                _current_agent.reset()
            except Exception:
                pass
    return "🔄 Conversation history reset.", [], []


# ==========================================
# Tab 2: Environments & Benchmark Suites
# ==========================================
def serialize_tools(tools):
    from needle.agent.tools import build_schema, _is_pydantic_model, pydantic_schema
    schemas = []
    for entry in tools or []:
        if isinstance(entry, dict):
            schemas.append(entry)
        elif _is_pydantic_model(entry):
            schemas.append(pydantic_schema(entry))
        elif callable(entry):
            schemas.append(getattr(entry, "_needle_tool", None) or build_schema(entry))
    return schemas


def env_inspect(env_name):
    mod = ENVIRONMENTS[env_name]
    tools = serialize_tools(mod.TOOLS)
    system = mod.SYSTEM
    cases = mod.TEST_CASES
    return (
        json.dumps(tools, indent=2),
        system or "(Default local date fact)",
        f"Registered Tools: {len(tools)} | Test Cases in Benchmark: {len(cases)}",
        pd.DataFrame([
            {
                "#": idx + 1,
                "Category": c.get("category", "default"),
                "Query": c.get("query"),
                "Expected Tool": ", ".join(call["name"] for call in c.get("calls", [])),
                "Critical": "🚨 Yes" if c.get("critical") else "No"
            }
            for idx, c in enumerate(cases)
        ])
    )


def env_single_test(env_name, query, min_conf):
    mod = ENVIRONMENTS[env_name]
    from needle.environments._harness import agent_for
    agent = agent_for(mod)
    agent.reset()
    res = agent.complete(query)
    conf = res.get("confidence", 0.0)
    calls = res.get("function_calls") or []
    
    if conf < min_conf and calls:
        status = f"Filtered (Confidence {conf:.3f} < {min_conf:.3f})"
    elif not calls:
        status = "Refused / No Call"
    else:
        status = f"Accepted ({len(calls)} calls)"

    return (
        status,
        format_confidence_html(conf),
        res.get("reasoning", ""),
        json.dumps(res, indent=2)
    )


def env_run_benchmark(env_name, min_conf):
    mod = ENVIRONMENTS[env_name]
    from needle.environments._harness import agent_for
    agent = agent_for(mod)
    failures, critical_failures = [], []
    rows = []

    for idx, case in enumerate(mod.TEST_CASES):
        agent.reset()
        response = agent.complete(case["query"])
        got = response.get("function_calls") or []
        validation = response.get("validation") or {}
        conf = response.get("confidence", 0.0)

        if got and (validation.get("ungrounded") or validation.get("negation")):
            got = []
        if got and (conf or 0.0) < min_conf:
            got = []

        want = case["calls"]
        ok = sorted(_key(c) for c in got) == sorted(_key(c) for c in want)

        if not ok:
            failures.append(case)
            if case.get("critical"):
                critical_failures.append(case)
            status = "❌ FAIL"
            if case.get("critical"):
                status = "🚨 CRITICAL FAIL"
        else:
            status = "✅ PASS"

        rows.append({
            "#": idx + 1,
            "Category": case.get("category", ""),
            "Query": case.get("query", ""),
            "Expected": json.dumps(want),
            "Actual": json.dumps(got),
            "Confidence": f"{conf:.2f}" if conf is not None else "N/A",
            "Status": status,
        })

    total = len(mod.TEST_CASES)
    passed = total - len(failures)
    pass_pct = round((passed / total) * 100, 1)
    threshold = round(0.9 * total)
    overall_pass = passed >= threshold and not critical_failures

    verdict_badge = "🟢 SUITE PASSED" if overall_pass else "🔴 SUITE FAILED"
    summary_text = (
        f"**{verdict_badge}**: {passed}/{total} Passed ({pass_pct}%) | "
        f"Required: {threshold}/{total} (90%) | Critical Failures: {len(critical_failures)}"
    )

    return summary_text, pd.DataFrame(rows)


# ==========================================
# Tab 3: Structured Extraction
# ==========================================
def extract_run(text, schema_json_str, system_facts, strict_mode):
    if not text.strip():
        return "⚠️ Please enter text to extract from.", "None", "0.0%", {}

    try:
        schema = json.loads(schema_json_str)
    except Exception as exc:
        return f"❌ Invalid JSON Schema: {exc}", "Error", "0.0%", {}

    try:
        result = needle.extract(
            text=text,
            schema=schema,
            system=system_facts or None,
            strict=strict_mode
        )
        if result is None:
            return (
                "🛑 No structured fields matched the text (Extraction Refusal).",
                "Empty / Refused",
                "0.0%",
                {}
            )
        return (
            "✅ Successfully extracted and validated structured record!",
            "Validated",
            "100%",
            result
        )
    except needle.ExtractionValidationError as err:
        return (
            f"🛡️ Hallucination Guard Activated: {err}",
            "Rejected (Ungrounded)",
            "0.0%",
            {"validation_error": str(err)}
        )
    except Exception as exc:
        return (
            f"❌ Extraction error: {exc}",
            "Failed",
            "0.0%",
            {"error": str(exc)}
        )


def load_extraction_preset(template_name):
    tpl = EXTRACTION_TEMPLATES[template_name]
    return tpl["text"], json.dumps(tpl["schema"], indent=2)


# ==========================================
# Tab 4: Whistle Speech-to-Text & Audio Agent
# ==========================================
def _format_live_transcript_html(committed, pending):
    committed = (committed or "").strip()
    pending = (pending or "").strip()
    if not committed and not pending:
        return (
            '<div class="live-speech-card">'
            '<span style="color: #64748b; font-size: 1.1rem; font-style: italic;">'
            '🎙️ Speak into the microphone... Words will appear live here as you speak.'
            '</span></div>'
        )
    html_parts = ['<div class="live-speech-card"><div>']
    if committed:
        html_parts.append(f'<span class="live-committed-text">{committed}</span>')
    if pending:
        html_parts.append(f' <span class="live-pending-text">{pending}</span>')
    html_parts.append('</div></div>')
    return "".join(html_parts)


def _render_live_outputs(
    state,
    is_active=False,
    status_label=None,
    tool_summary=None,
    tool_conf=None,
    tool_json=None,
):
    if state is None or not isinstance(state, dict):
        state = {
            "is_stream_open": False,
            "buffer": np.array([], dtype=np.float32),
            "last_raw_len": 0,
            "committed": "",
            "pending": "",
            "language": "",
            "received": 0.0,
            "last_pass_ms": 0.0,
            "words": [],
        }

    committed = state.get("committed", "")
    pending = state.get("pending", "")
    full_text = f"{committed} {pending}".strip()
    html_card = _format_live_transcript_html(committed, pending)

    if status_label:
        badge = status_label
    elif is_active:
        badge = '<span class="live-status-active"><span class="live-pulse-dot"></span> 🔴 Live Transcribing...</span>'
    else:
        badge = '<span class="live-status-idle">⏸️ Idle / Ready</span>'

    duration_str = f"{state.get('received', 0.0):.1f} s"
    lang_str = state.get("language") or "Auto"
    latency_str = f"{state.get('last_pass_ms', 0.0):.1f} ms"

    words_data = []
    for w in state.get("words", []):
        words_data.append({
            "Word": w.get("word", ""),
            "Start (s)": f"{w.get('start', 0.0):.2f}",
            "End (s)": f"{w.get('end', 0.0):.2f}",
            "Probability": f"{w.get('probability', 0.0):.2f}",
        })
    df_words = (
        pd.DataFrame(words_data)
        if words_data
        else pd.DataFrame([{"Message": "Words with timing will appear as phrases commit"}])
    )

    t_sum = tool_summary if tool_summary is not None else gr.update()
    t_conf = tool_conf if tool_conf is not None else gr.update()
    t_json = tool_json if tool_json is not None else gr.update()

    return (
        html_card,
        full_text,
        badge,
        duration_str,
        lang_str,
        latency_str,
        df_words,
        t_sum,
        t_conf,
        t_json,
        state,
    )


def _execute_voice_tool(transcript, tools_json, system_facts):
    text = (transcript or "").strip()
    if not text:
        return (
            "🛑 No transcribed speech available to execute tools on.",
            format_confidence_html(0.0),
            {},
        )
    try:
        agent = get_or_create_agent(tools_json, system_facts)
        res_needle = agent.complete(text)
        calls = res_needle.get("function_calls") or []
        conf = res_needle.get("confidence")
        conf_html = format_confidence_html(conf)
        summary = (
            f"🎙️ **Spoken Prompt**: \"{text}\"\n\n"
            f"🎯 **Generated Tool Calls**: {len(calls)} call(s)."
        )
        return summary, conf_html, res_needle
    except Exception as exc:
        return f"❌ Tool execution error: {exc}", format_confidence_html(0.0), {"error": str(exc)}


def whistle_live_stream_chunk(
    audio_chunk,
    state,
    language,
    keywords_str,
    auto_tool,
    tools_json,
    system_facts,
):
    if state is None or not isinstance(state, dict):
        state = {
            "is_stream_open": False,
            "buffer": np.array([], dtype=np.float32),
            "last_raw_len": 0,
            "committed": "",
            "pending": "",
            "language": "",
            "received": 0.0,
            "last_pass_ms": 0.0,
            "words": [],
        }

    if audio_chunk is None:
        return _render_live_outputs(state, is_active=state.get("is_stream_open", False))

    sr, raw_data = audio_chunk
    if raw_data is None or len(raw_data) == 0:
        return _render_live_outputs(state, is_active=state.get("is_stream_open", False))

    # Convert to mono float32 in [-1.0, 1.0]
    if raw_data.ndim > 1:
        raw_data = np.mean(raw_data, axis=-1)
    if np.issubdtype(raw_data.dtype, np.integer):
        max_val = float(np.iinfo(raw_data.dtype).max)
        raw_data = raw_data.astype(np.float32) / max_val
    else:
        raw_data = raw_data.astype(np.float32)

    # Detect cumulative vs delta audio from Gradio
    last_len = state.get("last_raw_len", 0)
    if len(raw_data) > last_len and last_len > 0:
        new_samples = raw_data[last_len:]
        state["last_raw_len"] = len(raw_data)
    else:
        new_samples = raw_data
        state["last_raw_len"] = len(raw_data)

    if len(new_samples) == 0:
        return _render_live_outputs(state, is_active=True)

    # Resample to 16 kHz if necessary
    if sr != SAMPLE_RATE:
        new_samples = soxr.resample(new_samples, sr, SAMPLE_RATE, quality="HQ")

    buf = state.get("buffer")
    if buf is None or len(buf) == 0:
        state["buffer"] = new_samples
    else:
        state["buffer"] = np.concatenate([buf, new_samples])

    state["is_stream_open"] = True
    lang = None if language == "Auto-detect" else language
    kw = [k.strip() for k in keywords_str.split(",") if k.strip()] if keywords_str else None

    # Feed ~0.5s chunks (8000 samples)
    while len(state["buffer"]) >= 8000:
        chunk = state["buffer"][:8000]
        state["buffer"] = state["buffer"][8000:]

        with _agent_lock:
            w = get_whistle()
            lib = w._bind()
            s, c = _samples(chunk)
            opt_lang, opt_kw = _options(lang, kw)
            lib.needle_stream_transcribe_process(s, c, opt_lang, opt_kw, w._buffer, len(w._buffer))
            res = json.loads(w._buffer.value.decode("utf-8", "replace"))

        if res.get("text"):
            state["committed"] += (" " if state["committed"] and res["text"] else "") + res["text"]
        state["pending"] = res.get("pending", "")
        state["language"] = res.get("language") or state.get("language", "")
        state["received"] = res.get("received", state.get("received", 0.0))
        state["last_pass_ms"] = res.get("pass_ms", state.get("last_pass_ms", 0.0))
        if res.get("words"):
            state["words"].extend(res["words"])

    return _render_live_outputs(state, is_active=True)


def whistle_live_stream_stop(
    state,
    auto_tool,
    tools_json,
    system_facts,
    language,
    keywords_str,
):
    if state is None or not isinstance(state, dict):
        return _render_live_outputs(state, is_active=False, status_label="⏹️ Recording Stopped")

    buf = state.get("buffer")
    lang = None if language == "Auto-detect" else language
    kw = [k.strip() for k in keywords_str.split(",") if k.strip()] if keywords_str else None

    with _agent_lock:
        w = get_whistle()
        lib = w._bind()
        if buf is not None and len(buf) > 0:
            s, c = _samples(buf)
            opt_lang, opt_kw = _options(lang, kw)
            lib.needle_stream_transcribe_process(s, c, opt_lang, opt_kw, w._buffer, len(w._buffer))
            res = json.loads(w._buffer.value.decode("utf-8", "replace"))
            if res.get("text"):
                state["committed"] += (" " if state["committed"] and res["text"] else "") + res["text"]
            if res.get("words"):
                state["words"].extend(res["words"])

        # Flush tail
        lib.needle_stream_transcribe_stop(w._buffer, len(w._buffer))
        res_stop = json.loads(w._buffer.value.decode("utf-8", "replace"))
        if res_stop.get("text"):
            state["committed"] += (" " if state["committed"] and res_stop["text"] else "") + res_stop["text"]
        if res_stop.get("words"):
            state["words"].extend(res_stop["words"])

    state["pending"] = ""
    state["is_stream_open"] = False
    state["buffer"] = np.array([], dtype=np.float32)
    state["last_raw_len"] = 0

    tool_summary, tool_conf, tool_json = None, None, None
    transcript = state["committed"].strip()
    if auto_tool and transcript:
        tool_summary, tool_conf, tool_json = _execute_voice_tool(transcript, tools_json, system_facts)

    return _render_live_outputs(
        state,
        is_active=False,
        status_label="✅ Live Recording Finished & Tail Committed",
        tool_summary=tool_summary,
        tool_conf=tool_conf,
        tool_json=tool_json,
    )


def whistle_live_stream_reset():
    state = {
        "is_stream_open": False,
        "buffer": np.array([], dtype=np.float32),
        "last_raw_len": 0,
        "committed": "",
        "pending": "",
        "language": "",
        "received": 0.0,
        "last_pass_ms": 0.0,
        "words": [],
    }
    with _agent_lock:
        try:
            w = get_whistle()
            lib = w._bind()
            lib.needle_stream_transcribe_stop(w._buffer, len(w._buffer))
        except Exception:
            pass

    return _render_live_outputs(
        state,
        is_active=False,
        status_label="🔄 Live Session Reset",
        tool_summary="Click '🚀 Run Tool Call on Live Transcript' to execute.",
        tool_conf=format_confidence_html(0.0),
        tool_json={},
    )


def whistle_run_tool_from_live(transcript_text, tools_json, system_facts):
    text = (transcript_text or "").strip()
    if not text:
        return (
            "⚠️ No spoken transcript available to execute tools on. Speak or record audio first.",
            format_confidence_html(0.0),
            {},
        )
    return _execute_voice_tool(text, tools_json, system_facts)


# Direct Hardware System Microphone Streamer
class LocalMicStreamer:
    def __init__(self):
        self._thread = None
        self._running = False
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._state = {
            "running": False,
            "committed": "",
            "pending": "",
            "language": "",
            "received": 0.0,
            "pass_ms": 0.0,
            "words": [],
            "error": None,
        }

    def is_running(self):
        return self._running

    def start(self, language=None, keywords=None):
        if self._running:
            return
        if sounddevice is None:
            raise RuntimeError("sounddevice is not installed: pip install sounddevice")

        self._running = True
        self._stop_event.clear()
        with self._lock:
            self._state = {
                "running": True,
                "committed": "",
                "pending": "",
                "language": language or "",
                "received": 0.0,
                "pass_ms": 0.0,
                "words": [],
                "error": None,
            }

        self._thread = threading.Thread(
            target=self._worker,
            args=(language, keywords),
            daemon=True
        )
        self._thread.start()

    def _worker(self, language, keywords):
        heard = queue.Queue()
        try:
            rate = int(sounddevice.query_devices(kind="input")["default_samplerate"])
            resampler = (
                soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32", quality="HQ")
                if rate != SAMPLE_RATE
                else None
            )

            def callback(indata, frames, time_info, status):
                mono = indata[:, 0] if indata.ndim > 1 else indata
                if resampler:
                    resampled = resampler.resample_chunk(mono)
                    if len(resampled) > 0:
                        heard.put(resampled)
                else:
                    heard.put(mono.copy())

            def chunks_gen():
                block = []
                held = 0
                while not self._stop_event.is_set() or not heard.empty():
                    try:
                        data = heard.get(timeout=0.15)
                    except queue.Empty:
                        continue
                    if data is not None and len(data) > 0:
                        block.append(data)
                        held += len(data)
                    if block and held >= 8000:
                        chunk_arr = np.concatenate(block)
                        yield chunk_arr
                        block, held = [], 0
                if block:
                    yield np.concatenate(block)

            with sounddevice.InputStream(
                samplerate=rate,
                channels=1,
                dtype="float32",
                callback=callback,
                blocksize=1024,
            ):
                w = get_whistle()
                with _agent_lock:
                    for step in w.stream(chunks_gen(), language=language, keywords=keywords):
                        with self._lock:
                            if step.get("text"):
                                self._state["committed"] += (" " if self._state["committed"] and step["text"] else "") + step["text"]
                            self._state["pending"] = step.get("pending", "")
                            self._state["language"] = step.get("language") or self._state["language"]
                            self._state["received"] = step.get("received", self._state["received"])
                            self._state["pass_ms"] = step.get("pass_ms", self._state["pass_ms"])
                            if step.get("words"):
                                self._state["words"].extend(step["words"])
        except Exception as exc:
            with self._lock:
                self._state["error"] = str(exc)
        finally:
            self._running = False
            with self._lock:
                self._state["running"] = False
                self._state["pending"] = ""

    def stop(self):
        if not self._running:
            return
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._running = False

    def get_snapshot(self):
        with self._lock:
            return dict(self._state)


_local_mic_streamer = LocalMicStreamer()


def whistle_local_mic_start(language, keywords_str):
    lang = None if language == "Auto-detect" else language
    kw = [k.strip() for k in keywords_str.split(",") if k.strip()] if keywords_str else None
    try:
        _local_mic_streamer.start(lang, kw)
        return (
            gr.Timer(active=True),
            '<span class="live-status-active"><span class="live-pulse-dot"></span> 🔴 Hardware Mic Listening...</span>',
        )
    except Exception as exc:
        return (
            gr.Timer(active=False),
            f'<span style="color: #ef4444;">❌ Mic error: {exc}</span>',
        )


def whistle_local_mic_stop(auto_tool, tools_json, system_facts):
    _local_mic_streamer.stop()
    snap = _local_mic_streamer.get_snapshot()
    transcript = snap.get("committed", "").strip()

    tool_summary, tool_conf, tool_json = None, None, None
    if auto_tool and transcript:
        tool_summary, tool_conf, tool_json = _execute_voice_tool(transcript, tools_json, system_facts)

    words_data = []
    for w in snap.get("words", []):
        words_data.append({
            "Word": w.get("word", ""),
            "Start (s)": f"{w.get('start', 0.0):.2f}",
            "End (s)": f"{w.get('end', 0.0):.2f}",
            "Probability": f"{w.get('probability', 0.0):.2f}",
        })
    df_words = (
        pd.DataFrame(words_data)
        if words_data
        else pd.DataFrame([{"Message": "Words with timing will appear as phrases commit"}])
    )

    t_sum = tool_summary if tool_summary is not None else gr.update()
    t_conf = tool_conf if tool_conf is not None else gr.update()
    t_json = tool_json if tool_json is not None else gr.update()

    return (
        gr.Timer(active=False),
        _format_live_transcript_html(snap.get("committed", ""), ""),
        transcript,
        '<span class="live-status-idle">⏹️ Hardware Mic Stopped</span>',
        f"{snap.get('received', 0.0):.1f} s",
        snap.get("language") or "Auto",
        f"{snap.get('pass_ms', 0.0):.1f} ms",
        df_words,
        t_sum,
        t_conf,
        t_json,
    )


def whistle_local_mic_poll():
    snap = _local_mic_streamer.get_snapshot()
    is_running = snap.get("running", False)
    committed = snap.get("committed", "")
    pending = snap.get("pending", "")
    full_text = f"{committed} {pending}".strip()
    html_card = _format_live_transcript_html(committed, pending)

    badge = (
        '<span class="live-status-active"><span class="live-pulse-dot"></span> 🔴 Hardware Mic Listening...</span>'
        if is_running
        else '<span class="live-status-idle">⏹️ Hardware Mic Idle</span>'
    )

    words_data = []
    for w in snap.get("words", []):
        words_data.append({
            "Word": w.get("word", ""),
            "Start (s)": f"{w.get('start', 0.0):.2f}",
            "End (s)": f"{w.get('end', 0.0):.2f}",
            "Probability": f"{w.get('probability', 0.0):.2f}",
        })
    df_words = (
        pd.DataFrame(words_data)
        if words_data
        else pd.DataFrame([{"Message": "Words with timing will appear as phrases commit"}])
    )

    return (
        html_card,
        full_text,
        badge,
        f"{snap.get('received', 0.0):.1f} s",
        snap.get("language") or "Auto",
        f"{snap.get('pass_ms', 0.0):.1f} ms",
        df_words,
    )


# Batch Audio Helpers
def whistle_transcribe_audio(audio_file, language, keywords_str, timestamps):
    if audio_file is None:
        return "⚠️ No audio provided.", "None", "0 ms", "0.0 tps", pd.DataFrame([])

    lang = None if language == "Auto-detect" else language
    keywords = [k.strip() for k in keywords_str.split(",") if k.strip()] if keywords_str else None

    try:
        t0 = time.time()
        res = needle.transcribe(
            audio_file,
            language=lang,
            keywords=keywords,
            word_timestamps=timestamps
        )
        dt = (time.time() - t0) * 1000

        text = res.get("text", "")
        detected_lang = res.get("language") or "N/A"
        ttft = f"{res.get('ttft_ms', 0.0):.1f} ms"
        decode_tps = f"{res.get('decode_tps', 0.0):.1f}"

        words_data = []
        for w in res.get("words", []):
            words_data.append({
                "Word": w.get("word", ""),
                "Start (s)": f"{w.get('start', 0.0):.2f}",
                "End (s)": f"{w.get('end', 0.0):.2f}",
                "Probability": f"{w.get('probability', 0.0):.2f}"
            })

        return (
            text if text else "(Silence or ambient noise — no speech detected)",
            detected_lang,
            ttft,
            decode_tps,
            pd.DataFrame(words_data) if words_data else pd.DataFrame([{"Message": "No timestamp data requested or available"}])
        )
    except Exception as exc:
        return f"❌ Transcription error: {exc}", "Error", "0 ms", "0.0 tps", pd.DataFrame([])


def whistle_audio_to_tool(audio_file, tools_json, system_facts, language, keywords_str):
    if audio_file is None:
        return "⚠️ Please provide audio input.", "None", "0.0%", {}

    lang = None if language == "Auto-detect" else language
    keywords = [k.strip() for k in keywords_str.split(",") if k.strip()] if keywords_str else None

    try:
        res_audio = needle.transcribe(audio_file, language=lang, keywords=keywords)
        transcript = res_audio.get("text", "").strip()
        if not transcript:
            return "🛑 Audio contained silence or unrecognized noise. No tool call made.", "None", "0.0%", {}

        summary, conf_html, res_needle = _execute_voice_tool(transcript, tools_json, system_facts)
        return summary, transcript, conf_html, res_needle
    except Exception as exc:
        return f"❌ Error in voice-to-tool workflow: {exc}", "", format_confidence_html(0.0), {"error": str(exc)}


# ==========================================
# Tab 5: Text Embeddings & Semantic Routing
# ==========================================
def compute_text_embedding(text):
    if not text.strip():
        return "⚠️ Please enter text to embed.", "0", pd.DataFrame([])

    try:
        agent = get_or_create_agent("[]", "")
        vec = agent.embed(text)
        dim = len(vec)
        norm = np.linalg.norm(vec)
        
        preview = [
            {"Index": i, "Value": f"{val:.6f}"}
            for i, val in enumerate(vec[:20])
        ]
        
        info = (
            f"**Vector Dimension**: `{dim}`\n\n"
            f"**L2 Norm**: `{norm:.4f}`\n\n"
            f"**Min / Max**: `{min(vec):.6f}` / `{max(vec):.6f}`\n\n"
            f"Showing first 20 dimensions:"
        )

        return info, str(dim), pd.DataFrame(preview)
    except Exception as exc:
        return f"❌ Embedding error: {exc}", "0", pd.DataFrame([])


def compute_similarity_matrix(text1, text2, text3, text4):
    texts = [t.strip() for t in [text1, text2, text3, text4] if t.strip()]
    if len(texts) < 2:
        return "⚠️ Please provide at least 2 non-empty texts to compare.", pd.DataFrame([])

    try:
        agent = get_or_create_agent("[]", "")
        vectors = [np.array(agent.embed(t)) for t in texts]

        # Calculate cosine similarity matrix
        matrix = []
        for i, v1 in enumerate(vectors):
            row = {}
            for j, v2 in enumerate(vectors):
                sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
                col_name = f"Text {j+1}"
                row[col_name] = f"{sim:.4f}"
            matrix.append(row)

        df = pd.DataFrame(matrix, index=[f"Text {i+1}" for i in range(len(texts))])
        summary = f"Computed {len(texts)}x{len(texts)} pairwise cosine similarity matrix using Needle 3 native embeddings."
        return summary, df
    except Exception as exc:
        return f"❌ Matrix error: {exc}", pd.DataFrame([])


def semantic_router_demo(user_query, tools_catalog_json):
    if not user_query.strip():
        return "⚠️ Please enter a user query.", pd.DataFrame([])

    try:
        tools = json.loads(tools_catalog_json)
    except Exception as exc:
        return f"❌ Invalid JSON tools catalog: {exc}", pd.DataFrame([])

    try:
        agent = get_or_create_agent("[]", "")
        q_emb = np.array(agent.embed(user_query))
        q_norm = np.linalg.norm(q_emb)

        ranks = []
        for t in tools:
            name = t.get("name", "unnamed")
            desc = t.get("description", "")
            t_text = f"{name}: {desc}"
            t_emb = np.array(agent.embed(t_text))
            t_norm = np.linalg.norm(t_emb)
            sim = float(np.dot(q_emb, t_emb) / (q_norm * t_norm))
            ranks.append({
                "Tool Name": name,
                "Description": desc,
                "Similarity Score": sim,
                "Formatted Score": f"{sim * 100:.2f}%"
            })

        ranks.sort(key=lambda x: x["Similarity Score"], reverse=True)

        df = pd.DataFrame([
            {
                "Rank": i + 1,
                "Tool": r["Tool Name"],
                "Similarity": r["Formatted Score"],
                "Description": r["Description"],
            }
            for i, r in enumerate(ranks)
        ])

        top = ranks[0]
        status = f"🎯 Top Routed Tool: **`{top['Tool Name']}`** (Similarity: {top['Formatted Score']})"
        return status, df
    except Exception as exc:
        return f"❌ Router demo error: {exc}", pd.DataFrame([])


# ==========================================
# Tab 6: Platform, Models & Training Hub
# ==========================================
def download_resource(spec, out_dir):
    try:
        out_dir = out_dir or "."
        os.makedirs(out_dir, exist_ok=True)
        from needle.agent import fetch
        from needle.cli import _download_target

        kind, target = _download_target(spec)
        lines = [f"Starting download for `{spec}` (target kind: {kind})..."]

        if kind == "base":
            path = fetch.fetch_weights(target, out_dir)
            size_mb = os.path.getsize(path) / 1e6
            lines.append(f"✅ Downloaded weights: `{path}` ({size_mb:.2f} MB)")
        elif kind == "platform":
            paths = fetch.download_platform(target, out_dir, generation=3)
            lines.append(f"✅ Downloaded platform files ({len(paths)} files):")
            for p in paths:
                lines.append(f"  • `{p}` ({os.path.getsize(p) / 1e6:.2f} MB)")
        elif kind == "checkpoint":
            path = fetch.fetch_checkpoint(target, os.path.join(out_dir, fetch.CHECKPOINT_PREFIX), generation=3)
            lines.append(f"✅ Downloaded checkpoint: `{path}` ({os.path.getsize(path) / 1e6:.2f} MB)")
        else:
            lines.append(f"Downloaded target {target} to {out_dir}")

        return "\n".join(lines)
    except Exception as exc:
        return f"❌ Download error: {exc}"


def check_platform_billing(api_key):
    try:
        client = Platform(api_key=api_key or None)
        info = client.billing()
        return json.dumps(info, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


def check_platform_jobs(api_key):
    try:
        client = Platform(api_key=api_key or None)
        jobs = client._call("GET", "jobs")
        return json.dumps(jobs, indent=2)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


# ==========================================
# Gradio App Assembly
# ==========================================
def create_app():
    with gr.Blocks(title="Needle 3 & Whistle Studio") as app:
        # Header banner
        gr.HTML(
            f"""
            <div class="needle-hero">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:16px;">
                    <div>
                        <h1 style="margin:0; font-size:2rem; font-weight:800; color:#F8FAFC; letter-spacing:-0.02em;">
                            Needle 3 & Whistle Studio
                        </h1>
                        <p style="margin:6px 0 0 0; color:#94A3B8; font-size:1.05rem;">
                            On-Device Foundation Model for Tool Calling, Structured Extraction, Embeddings & Speech
                        </p>
                    </div>
                    <div>
                        <span class="needle-badge badge-model">Needle 3.2.1</span>
                        <span class="needle-badge badge-speech">Whistle STT</span>
                        <span class="needle-badge badge-engine">Laddered SAN Engine</span>
                    </div>
                </div>
            </div>
            """
        )

        with gr.Tabs():
            # -----------------------------------------------------------
            # TAB 1: Agent & Tool Calling Playground
            # -----------------------------------------------------------
            with gr.Tab("🎯 Tool Calling Playground", id="tab_playground"):
                with gr.Row():
                    # Left column: Controls & Input
                    with gr.Column(scale=5):
                        gr.Markdown("### 1. User Request & Tools")
                        playground_query = gr.Textbox(
                            label="User Query",
                            placeholder="e.g. Turn on the living room lights and set brightness to 60%",
                            value="Turn on the living room lights and set brightness to 60%",
                            lines=2,
                        )

                        # Sample query chips
                        gr.Markdown("**Quick Presets:**")
                        with gr.Row():
                            btn_sample_1 = gr.Button("💡 Dim Study Lights", size="sm")
                            btn_sample_2 = gr.Button("🌡️ AC to 21°C", size="sm")
                            btn_sample_3 = gr.Button("💸 Send $50 to Alice", size="sm")
                            btn_sample_4 = gr.Button("🎵 Play Daft Punk", size="sm")
                            btn_sample_refusal = gr.Button("🛑 Off-topic Refusal", size="sm")

                        with gr.Accordion("⚙️ Tool Definitions (JSON Schema)", open=False):
                            playground_tools = gr.Code(
                                label="Active Tools Schema",
                                language="json",
                                value=json.dumps(DEFAULT_TOOLS, indent=2),
                                lines=14,
                            )

                        with gr.Accordion("🌐 Environment State & System Facts", open=False):
                            playground_system = gr.Textbox(
                                label="System Facts (date, locale, device, battery)",
                                placeholder="date: 2026-10-12 Mon 00:45; locale: en-US; device: phone",
                                value="locale: en-US; device: smart-speaker",
                                lines=2,
                            )
                            playground_autodate = gr.Checkbox(
                                label="Auto-inject Current Date Fact (Licensed Relative Dates)",
                                value=True,
                            )

                        with gr.Row():
                            playground_mode = gr.Radio(
                                choices=["Model Step (agent.complete)", "Agentic Loop (agent.run)"],
                                value="Model Step (agent.complete)",
                                label="Execution Mode",
                            )
                            playground_strict = gr.Checkbox(
                                label="Strict Grounding Mode",
                                value=True,
                                info="Rejects ungrounded or fabricated values",
                            )

                        with gr.Row():
                            btn_run_playground = gr.Button("⚡ Execute Request", variant="primary", scale=2)
                            btn_reset_playground = gr.Button("🔄 Reset Agent", variant="secondary", scale=1)

                    # Right column: Live Metrics & Structured Output
                    with gr.Column(scale=6):
                        gr.Markdown("### 2. Live Model Output & Calibrated Confidence")
                        
                        # Top Metrics Bar
                        with gr.Row():
                            with gr.Column(scale=2):
                                playground_conf_box = gr.HTML(
                                    label="Calibrated Confidence",
                                    value=format_confidence_html(None),
                                )
                            with gr.Column(scale=1):
                                playground_prefill = gr.Textbox(label="Prefill TPS", value="0.0", interactive=False)
                            with gr.Column(scale=1):
                                playground_decode = gr.Textbox(label="Decode TPS", value="0.0", interactive=False)
                            with gr.Column(scale=1):
                                playground_ram = gr.Textbox(label="Peak RAM", value="0.0 MB", interactive=False)

                        playground_status = gr.Textbox(label="Status / Diagnostics", lines=2, interactive=False)
                        playground_reasoning = gr.Textbox(
                            label="Model Reasoning (Parameter Derivation)",
                            lines=2,
                            interactive=False,
                            placeholder="Reasoning trace explaining how parameters are derived...",
                        )

                        with gr.Tabs():
                            with gr.Tab("Tool Call Envelope"):
                                playground_json_output = gr.JSON(label="Full Envelope JSON")
                            with gr.Tab("Execution Results"):
                                playground_exec_results = gr.JSON(label="Executed Results")

                # State
                history_state = gr.State([])

                # Button bindings
                btn_sample_1.click(
                    fn=lambda: "Dim the study lights to 30%",
                    outputs=playground_query
                )
                btn_sample_2.click(
                    fn=lambda: "Set the thermostat to 21 degrees in cool mode",
                    outputs=playground_query
                )
                btn_sample_3.click(
                    fn=lambda: "Send $50 to Alice for lunch",
                    outputs=playground_query
                )
                btn_sample_4.click(
                    fn=lambda: "Play Get Lucky on the living room speaker",
                    outputs=playground_query
                )
                btn_sample_refusal.click(
                    fn=lambda: "What is the capital of France and who was Napoleon?",
                    outputs=playground_query
                )

                btn_run_playground.click(
                    fn=playground_run,
                    inputs=[
                        playground_query,
                        playground_tools,
                        playground_system,
                        playground_autodate,
                        playground_mode,
                        playground_strict,
                        history_state,
                    ],
                    outputs=[
                        playground_status,
                        playground_reasoning,
                        playground_conf_box,
                        playground_prefill,
                        playground_decode,
                        playground_ram,
                        playground_json_output,
                        playground_exec_results,
                        history_state,
                    ],
                )

                btn_reset_playground.click(
                    fn=playground_reset,
                    outputs=[playground_status, playground_json_output, history_state],
                )

            # -----------------------------------------------------------
            # TAB 2: Environments & Benchmark Suites
            # -----------------------------------------------------------
            with gr.Tab("🌐 Environments & Benchmarks", id="tab_environments"):
                gr.Markdown(
                    "Needle ships 6 ready-made, frozen tool environments with full test suites "
                    "measuring exact-match tool calling accuracy."
                )
                with gr.Row():
                    env_selector = gr.Dropdown(
                        choices=list(ENVIRONMENTS.keys()),
                        value="Smart Home",
                        label="Select Prebuilt Environment",
                        scale=3,
                    )
                    env_info_badge = gr.Textbox(
                        label="Environment Stats",
                        value="Select an environment to view details",
                        scale=3,
                        interactive=False,
                    )

                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("#### Single Query Interactive Test")
                        env_test_query = gr.Textbox(
                            label="Test Query for Environment",
                            placeholder="e.g. dim the study lights to 30 percent",
                            value="dim the study lights to 30 percent",
                        )
                        env_min_conf = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.4,
                            step=0.05,
                            label="Confidence Gate Threshold",
                            info="Treats calls below threshold as refusals",
                        )
                        btn_env_test = gr.Button("Test Query Against Environment", variant="primary")

                        env_single_status = gr.Textbox(label="Gate Verdict", interactive=False)
                        env_single_conf = gr.HTML(label="Calibrated Confidence")
                        env_single_reasoning = gr.Textbox(label="Reasoning", lines=2, interactive=False)
                        env_single_raw = gr.Code(label="Raw Model Output", language="json", lines=6)

                    with gr.Column(scale=6):
                        gr.Markdown("#### Acceptance Test Suite Runner")
                        gr.Markdown(
                            "Runs all frozen test cases for this environment and scores against "
                            "the 90% acceptance threshold."
                        )
                        btn_run_suite = gr.Button("🚀 Run Benchmark Acceptance Suite", variant="secondary")
                        env_benchmark_summary = gr.Markdown("Benchmark ready to run.")
                        env_benchmark_table = gr.Dataframe(
                            label="Benchmark Test Results",
                            headers=["#", "Category", "Query", "Expected", "Actual", "Confidence", "Status"],
                            wrap=True,
                            interactive=False,
                        )

                with gr.Accordion("📋 Inspect Environment Schemas & Test Cases", open=False):
                    with gr.Row():
                        env_tools_view = gr.Code(label="Environment Tools JSON", language="json", lines=12)
                        env_system_view = gr.Textbox(label="Environment System Facts", lines=4)
                    env_cases_table = gr.Dataframe(label="Registered Acceptance Cases", interactive=False)

                # Callbacks for environment
                env_selector.change(
                    fn=env_inspect,
                    inputs=[env_selector],
                    outputs=[env_tools_view, env_system_view, env_info_badge, env_cases_table],
                )

                btn_env_test.click(
                    fn=env_single_test,
                    inputs=[env_selector, env_test_query, env_min_conf],
                    outputs=[env_single_status, env_single_conf, env_single_reasoning, env_single_raw],
                )

                btn_run_suite.click(
                    fn=env_run_benchmark,
                    inputs=[env_selector, env_min_conf],
                    outputs=[env_benchmark_summary, env_benchmark_table],
                )

            # -----------------------------------------------------------
            # TAB 3: Structured Extraction
            # -----------------------------------------------------------
            with gr.Tab("📋 Structured Extraction", id="tab_extraction"):
                gr.Markdown(
                    "### One-Shot Structured JSON Extraction\n"
                    "Declare a typed schema, provide unstructured text, and receive strictly typed JSON. "
                    "The byte-level grammar guarantees valid schemas, while grounding validation eliminates hallucinations."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("#### Choose Template or Custom Document")
                        extract_preset = gr.Dropdown(
                            choices=list(EXTRACTION_TEMPLATES.keys()),
                            value="Invoice / Receipt",
                            label="Load Extraction Template",
                        )
                        extract_input_text = gr.Textbox(
                            label="Unstructured Document / Messy Text",
                            value=EXTRACTION_TEMPLATES["Invoice / Receipt"]["text"],
                            lines=6,
                        )
                        extract_schema = gr.Code(
                            label="Target Schema (JSON Schema / Pydantic Spec)",
                            language="json",
                            value=json.dumps(EXTRACTION_TEMPLATES["Invoice / Receipt"]["schema"], indent=2),
                            lines=12,
                        )
                        with gr.Row():
                            extract_system = gr.Textbox(
                                label="Optional Context / Facts",
                                placeholder="date: 2026-10-12",
                                value="",
                            )
                            extract_strict = gr.Checkbox(
                                label="Strict Grounding Protection",
                                value=True,
                                info="Prevents hallucinated dates, totals or negated fields",
                            )

                        btn_run_extract = gr.Button("🔍 Extract Structured Record", variant="primary")

                    with gr.Column(scale=6):
                        gr.Markdown("#### Extraction Results & Validation")
                        extract_status = gr.Textbox(label="Extraction Status", interactive=False)
                        with gr.Row():
                            extract_valid_state = gr.Textbox(label="Validation Check", value="Ready", interactive=False)
                            extract_pct = gr.Textbox(label="Grammar Compliance", value="100%", interactive=False)
                        extract_output_json = gr.JSON(label="Extracted Typed Record")

                # Template selector binding
                extract_preset.change(
                    fn=load_extraction_preset,
                    inputs=[extract_preset],
                    outputs=[extract_input_text, extract_schema],
                )

                btn_run_extract.click(
                    fn=extract_run,
                    inputs=[extract_input_text, extract_schema, extract_system, extract_strict],
                    outputs=[extract_status, extract_valid_state, extract_pct, extract_output_json],
                )

            # -----------------------------------------------------------
            # TAB 4: Whistle Speech-to-Text & Audio Agent
            # -----------------------------------------------------------
            with gr.Tab("🎙️ Whistle Speech-to-Text", id="tab_whistle"):
                gr.Markdown(
                    "### Whistle: 16.9 MB High-Performance Speech-to-Text Engine\n"
                    "Shares Needle's native binary engine and quantisation. Transcribes 16 kHz audio with zero hallucinations "
                    "on silence, provides real-time streaming recognition, and connects directly into Needle for live voice-to-tool calling."
                )

                with gr.Tabs():
                    # -------------------------------------------------------
                    # SUBTAB 1: LIVE AUDIO STREAMING
                    # -------------------------------------------------------
                    with gr.Tab("🔴 Live Audio Transcribing (Real-Time Voice)", id="subtab_whistle_live"):
                        gr.Markdown(
                            "**Live Voice Transcriber**: Transcribes your voice in real time while you speak! "
                            "Unconfirmed pending speech updates dynamically in cyan and locks in permanently as phrases complete."
                        )
                        live_stream_state = gr.State()
                        live_mic_timer = gr.Timer(value=0.3, active=False)

                        with gr.Row():
                            # Left column: Controls & Input
                            with gr.Column(scale=5):
                                with gr.Tabs():
                                    with gr.Tab("🌐 Web Browser Microphone"):
                                        gr.Markdown("*Click the microphone below to start speaking. Audio streams to Whistle live as you talk!*")
                                        live_audio_input = gr.Audio(
                                            label="🔴 Live Microphone Stream (Speak & Stream)",
                                            sources=["microphone"],
                                            streaming=True,
                                            format="wav",
                                            type="numpy",
                                        )

                                    with gr.Tab("💻 Local Hardware Microphone"):
                                        gr.Markdown(
                                            "*Directly captures from your PC's hardware microphone with ultra-low latency via SoundDevice.*"
                                        )
                                        with gr.Row():
                                            btn_local_mic_start = gr.Button("🎙️ Start Local Hardware Mic", variant="primary")
                                            btn_local_mic_stop = gr.Button("⏹️ Stop Local Hardware Mic", variant="stop")

                                with gr.Row():
                                    live_audio_lang = gr.Dropdown(
                                        choices=["Auto-detect"] + list(LANGUAGES),
                                        value="Auto-detect",
                                        label="Language",
                                        scale=1,
                                    )
                                    live_audio_auto_tool = gr.Checkbox(
                                        label="⚡ Auto-execute Tool Call when speech stops",
                                        value=False,
                                        scale=2,
                                    )

                                live_audio_keywords = gr.Textbox(
                                    label="Keyword Biasing (favour specialized words)",
                                    placeholder="e.g. Needle, Whistle, Siobhan, thermostat, lights",
                                    value="Needle, Whistle",
                                )

                                with gr.Row():
                                    btn_run_tool_from_live = gr.Button("🚀 Run Tool Call on Live Transcript", variant="primary")
                                    btn_live_reset = gr.Button("🔄 Clear / Reset Live Session", variant="secondary")

                            # Right column: Live Outputs
                            with gr.Column(scale=6):
                                gr.Markdown("#### Real-Time Transcription Output")
                                live_status_badge = gr.HTML(
                                    value='<span class="live-status-idle">⏸️ Idle / Ready to speak</span>',
                                    label="Stream Status",
                                )

                                # Visual speech card displaying committed words + live pending words
                                live_speech_html = gr.HTML(
                                    value=_format_live_transcript_html("", ""),
                                    label="Live Spoken Stream",
                                )

                                with gr.Row():
                                    live_detected_lang = gr.Textbox(label="Detected Language", value="Auto", interactive=False)
                                    live_received_sec = gr.Textbox(label="Audio Received", value="0.0 s", interactive=False)
                                    live_pass_latency = gr.Textbox(label="Pass Latency", value="0.0 ms", interactive=False)

                                live_transcript_plain = gr.Textbox(
                                    label="Complete Transcribed Text",
                                    lines=3,
                                    interactive=False,
                                    placeholder="Live transcription text appears here...",
                                )

                                with gr.Tabs():
                                    with gr.Tab("Word Timestamps Table"):
                                        live_words_table = gr.Dataframe(
                                            label="Committed Words Breakdown",
                                            headers=["Word", "Start (s)", "End (s)", "Probability"],
                                            interactive=False,
                                        )
                                    with gr.Tab("Voice-to-Tool Result"):
                                        live_voice_tool_summary = gr.Markdown("Tool calls triggered from live speech will appear here.")
                                        live_voice_tool_conf = gr.HTML(label="Needle Confidence")
                                        live_voice_tool_json = gr.JSON(label="Resulting Function Call")

                    # -------------------------------------------------------
                    # SUBTAB 2: BATCH AUDIO FILE / RECORDING
                    # -------------------------------------------------------
                    with gr.Tab("📁 Audio File & Batch Recording", id="subtab_whistle_batch"):
                        gr.Markdown(
                            "**Batch Audio Transcription**: Upload an existing WAV audio file or record a single audio clip "
                            "to transcribe in one pass or execute voice-to-tool commands."
                        )
                        with gr.Row():
                            with gr.Column(scale=5):
                                audio_input = gr.Audio(
                                    label="Record from Microphone or Upload Audio (16 kHz)",
                                    sources=["microphone", "upload"],
                                    type="filepath",
                                )
                                with gr.Row():
                                    audio_lang = gr.Dropdown(
                                        choices=["Auto-detect"] + list(LANGUAGES),
                                        value="Auto-detect",
                                        label="Speech Language",
                                    )
                                    audio_timestamps = gr.Checkbox(
                                        label="Word-level Timestamps",
                                        value=True,
                                    )
                                audio_keywords = gr.Textbox(
                                    label="Keyword Biasing (favour specialized words)",
                                    placeholder="e.g. Needle, Whistle, Siobhan, thermostat",
                                    value="",
                                )

                                with gr.Row():
                                    btn_transcribe_only = gr.Button("📝 Transcribe Audio Only", variant="secondary")
                                    btn_voice_to_tool = gr.Button("⚡ Speech-to-Tool Calling", variant="primary")

                            with gr.Column(scale=6):
                                gr.Markdown("#### Batch Transcription Output")
                                with gr.Row():
                                    audio_detected_lang = gr.Textbox(label="Language", interactive=False)
                                    audio_ttft = gr.Textbox(label="Time to First Token (TTFT)", interactive=False)
                                    audio_tps = gr.Textbox(label="Decode TPS", interactive=False)

                                audio_transcript_out = gr.Textbox(
                                    label="Transcribed Text",
                                    lines=3,
                                    interactive=False,
                                    placeholder="Speech transcript will appear here...",
                                )

                                with gr.Tabs():
                                    with gr.Tab("Word Timestamps Table"):
                                        audio_words_table = gr.Dataframe(
                                            label="Words Breakdown",
                                            headers=["Word", "Start (s)", "End (s)", "Probability"],
                                            interactive=False,
                                        )
                                    with gr.Tab("Voice-to-Tool Result"):
                                        voice_tool_summary = gr.Markdown("Click 'Speech-to-Tool Calling' to run end-to-end voice tool execution.")
                                        voice_tool_conf = gr.HTML(label="Needle Confidence")
                                        voice_tool_json = gr.JSON(label="Resulting Function Call")

                # Browser mic live streaming
                live_audio_input.stream(
                    fn=whistle_live_stream_chunk,
                    inputs=[
                        live_audio_input,
                        live_stream_state,
                        live_audio_lang,
                        live_audio_keywords,
                        live_audio_auto_tool,
                        playground_tools,
                        playground_system,
                    ],
                    outputs=[
                        live_speech_html,
                        live_transcript_plain,
                        live_status_badge,
                        live_received_sec,
                        live_detected_lang,
                        live_pass_latency,
                        live_words_table,
                        live_voice_tool_summary,
                        live_voice_tool_conf,
                        live_voice_tool_json,
                        live_stream_state,
                    ],
                    stream_every=0.5,
                )

                live_audio_input.stop_recording(
                    fn=whistle_live_stream_stop,
                    inputs=[
                        live_stream_state,
                        live_audio_auto_tool,
                        playground_tools,
                        playground_system,
                        live_audio_lang,
                        live_audio_keywords,
                    ],
                    outputs=[
                        live_speech_html,
                        live_transcript_plain,
                        live_status_badge,
                        live_received_sec,
                        live_detected_lang,
                        live_pass_latency,
                        live_words_table,
                        live_voice_tool_summary,
                        live_voice_tool_conf,
                        live_voice_tool_json,
                        live_stream_state,
                    ],
                )

                # Reset button
                btn_live_reset.click(
                    fn=whistle_live_stream_reset,
                    inputs=[],
                    outputs=[
                        live_speech_html,
                        live_transcript_plain,
                        live_status_badge,
                        live_received_sec,
                        live_detected_lang,
                        live_pass_latency,
                        live_words_table,
                        live_voice_tool_summary,
                        live_voice_tool_conf,
                        live_voice_tool_json,
                        live_stream_state,
                    ],
                )

                # Run Tool Call from live transcript button
                btn_run_tool_from_live.click(
                    fn=whistle_run_tool_from_live,
                    inputs=[
                        live_transcript_plain,
                        playground_tools,
                        playground_system,
                    ],
                    outputs=[
                        live_voice_tool_summary,
                        live_voice_tool_conf,
                        live_voice_tool_json,
                    ],
                )

                # Local hardware mic controls
                btn_local_mic_start.click(
                    fn=whistle_local_mic_start,
                    inputs=[live_audio_lang, live_audio_keywords],
                    outputs=[live_mic_timer, live_status_badge],
                )

                btn_local_mic_stop.click(
                    fn=whistle_local_mic_stop,
                    inputs=[
                        live_audio_auto_tool,
                        playground_tools,
                        playground_system,
                    ],
                    outputs=[
                        live_mic_timer,
                        live_speech_html,
                        live_transcript_plain,
                        live_status_badge,
                        live_received_sec,
                        live_detected_lang,
                        live_pass_latency,
                        live_words_table,
                        live_voice_tool_summary,
                        live_voice_tool_conf,
                        live_voice_tool_json,
                    ],
                )

                live_mic_timer.tick(
                    fn=whistle_local_mic_poll,
                    inputs=[],
                    outputs=[
                        live_speech_html,
                        live_transcript_plain,
                        live_status_badge,
                        live_received_sec,
                        live_detected_lang,
                        live_pass_latency,
                        live_words_table,
                    ],
                )

                # Batch transcribe only binding
                btn_transcribe_only.click(
                    fn=whistle_transcribe_audio,
                    inputs=[audio_input, audio_lang, audio_keywords, audio_timestamps],
                    outputs=[
                        audio_transcript_out,
                        audio_detected_lang,
                        audio_ttft,
                        audio_tps,
                        audio_words_table,
                    ],
                )

                # Batch voice to tool binding
                btn_voice_to_tool.click(
                    fn=whistle_audio_to_tool,
                    inputs=[
                        audio_input,
                        playground_tools,
                        playground_system,
                        audio_lang,
                        audio_keywords,
                    ],
                    outputs=[
                        voice_tool_summary,
                        audio_transcript_out,
                        voice_tool_conf,
                        voice_tool_json,
                    ],
                )

            # -----------------------------------------------------------
            # TAB 5: Embeddings & Semantic Routing
            # -----------------------------------------------------------
            with gr.Tab("🧠 Embeddings & Routing", id="tab_embeddings"):
                gr.Markdown(
                    "### Needle 3 Text Embeddings & Local Semantic Routing\n"
                    "Needle 3 includes a native 3072-dimensional embedding head (`agent.embed`). "
                    "Use it for local vector matching, tool retrieval across large catalogs (>5 tools), and semantic search."
                )
                with gr.Tabs():
                    with gr.Tab("Sentence Embedding Inspector"):
                        with gr.Row():
                            with gr.Column():
                                emb_text_in = gr.Textbox(
                                    label="Sentence / Query to Embed",
                                    value="Turn off all the lights in the house",
                                    lines=2,
                                )
                                btn_get_emb = gr.Button("Calculate 3072-dim Embedding", variant="primary")
                            with gr.Column():
                                emb_stats = gr.Markdown("Vector statistics will appear here.")
                                emb_dim_box = gr.Textbox(label="Vector Dimensions", value="3072", interactive=False)
                                emb_preview_df = gr.Dataframe(label="Embedding Slice Preview", interactive=False)

                        btn_get_emb.click(
                            fn=compute_text_embedding,
                            inputs=[emb_text_in],
                            outputs=[emb_stats, emb_dim_box, emb_preview_df],
                        )

                    with gr.Tab("Cosine Similarity Matrix"):
                        gr.Markdown("Compare up to 4 texts to test local semantic alignment.")
                        with gr.Row():
                            sim_t1 = gr.Textbox(label="Text 1", value="dim the living room lights to 30%")
                            sim_t2 = gr.Textbox(label="Text 2", value="switch on the study lamp")
                        with gr.Row():
                            sim_t3 = gr.Textbox(label="Text 3", value="transfer fifty dollars to bob")
                            sim_t4 = gr.Textbox(label="Text 4", value="bake a chocolate birthday cake")
                        btn_calc_sim = gr.Button("Compute Cosine Similarity Matrix", variant="primary")
                        sim_summary = gr.Markdown("Matrix output:")
                        sim_df = gr.Dataframe(label="Pairwise Cosine Similarity", interactive=False)

                        btn_calc_sim.click(
                            fn=compute_similarity_matrix,
                            inputs=[sim_t1, sim_t2, sim_t3, sim_t4],
                            outputs=[sim_summary, sim_df],
                        )

                    with gr.Tab("Semantic Tool Retrieval Router"):
                        gr.Markdown(
                            "Simulates how Needle retrieves the top-5 tools from a large catalog "
                            "before passing them to the grammar-constrained decoder."
                        )
                        with gr.Row():
                            with gr.Column():
                                router_query = gr.Textbox(
                                    label="User Command",
                                    value="Can you chill the bedroom down to 19 degrees?",
                                )
                                router_catalog = gr.Code(
                                    label="Available Tools in Catalog",
                                    language="json",
                                    value=json.dumps(DEFAULT_TOOLS, indent=2),
                                    lines=12,
                                )
                                btn_run_router = gr.Button("🎯 Rank & Route Tools by Embedding", variant="primary")
                            with gr.Column():
                                router_status = gr.Markdown("Routing evaluation:")
                                router_ranks_df = gr.Dataframe(
                                    label="Ranked Tools (Nearest Neighbor Cosine Match)",
                                    interactive=False,
                                )

                        btn_run_router.click(
                            fn=semantic_router_demo,
                            inputs=[router_query, router_catalog],
                            outputs=[router_status, router_ranks_df],
                        )

            # -----------------------------------------------------------
            # TAB 6: Platform & Training Hub
            # -----------------------------------------------------------
            with gr.Tab("🚀 Model Hub & Platform", id="tab_platform"):
                gr.Markdown(
                    "### Needle Model Downloader, Hosted Platform & Training Hub\n"
                    "Manage local weights, download platform engines, interact with Cactus Compute cloud jobs, "
                    "or inspect local LoRA fine-tuning workflows."
                )
                with gr.Tabs():
                    with gr.Tab("Model & Engine Downloader"):
                        with gr.Row():
                            with gr.Column():
                                dl_spec = gr.Dropdown(
                                    choices=[
                                        "needle3",
                                        "whistle",
                                        "needle3.safetensors",
                                        "windows-x86_64",
                                        "linux-x86_64",
                                        "macos-arm64",
                                        "wasm",
                                    ],
                                    value="needle3",
                                    label="Select Target to Download",
                                )
                                dl_out = gr.Textbox(
                                    label="Destination Directory",
                                    value="downloads",
                                )
                                btn_download = gr.Button("⬇️ Download Target", variant="primary")
                            with gr.Column():
                                dl_log = gr.Code(label="Download Status", lines=10)

                        btn_download.click(
                            fn=download_resource,
                            inputs=[dl_spec, dl_out],
                            outputs=dl_log,
                        )

                    with gr.Tab("Cactus Compute Cloud Platform"):
                        gr.Markdown(
                            "Connect to the hosted platform at `cactuscompute.com/v1` using your API key "
                            "to inspect jobs, check quotas, and submit multi-depth fine-tuning runs."
                        )
                        with gr.Row():
                            with gr.Column():
                                platform_key = gr.Textbox(
                                    label="Cactus API Key (NEEDLE_API_KEY)",
                                    type="password",
                                    value=os.environ.get("NEEDLE_API_KEY", ""),
                                    placeholder="needle_ft_...",
                                )
                                with gr.Row():
                                    btn_platform_billing = gr.Button("💳 Check Account Billing")
                                    btn_platform_jobs = gr.Button("📂 List Platform Jobs")
                            with gr.Column():
                                platform_res = gr.Code(label="Platform Response", language="json", lines=12)

                        btn_platform_billing.click(
                            fn=check_platform_billing,
                            inputs=[platform_key],
                            outputs=platform_res,
                        )
                        btn_platform_jobs.click(
                            fn=check_platform_jobs,
                            inputs=[platform_key],
                            outputs=platform_res,
                        )

                    with gr.Tab("Local LoRA Training & Build (.cact)"):
                        gr.Markdown(
                            "#### Train LoRA Adapters Locally (JAX) & Build `.cact` Binaries\n\n"
                            "1. **Generate Training Data**: Synthesize 500-1000 examples with your tools:\n"
                            "```sh\n"
                            "needle generate-data --tools my_tools.json --num-samples 500 --output data.jsonl\n"
                            "```\n"
                            "2. **Fine-tune LoRA**: Train on CPU, Apple Silicon (Metal), or CUDA:\n"
                            "```sh\n"
                            "needle finetune data.jsonl --epochs 3 --lr 1e-4 --lora-rank 16 --out adapter.safetensors\n"
                            "```\n"
                            "3. **Build Deployable `.cact`**: Merge LoRA and quantize to 4-bit:\n"
                            "```sh\n"
                            "needle build checkpoints/needle3.safetensors --lora adapter.safetensors --layers 8 --out custom.cact\n"
                            "```\n"
                            "4. **Run In Inference**:\n"
                            "```python\n"
                            "agent = needle.Needle(weights=\"custom.cact\", tools=[...])\n"
                            "```"
                        )

        # Footer
        gr.HTML(
            """
            <div style="text-align:center; padding:20px; color:#64748B; font-size:0.85rem; border-top:1px solid #1E293B; margin-top:30px;">
                Cactus Compute • Needle 3 Foundation Model • Laddered Simple Attention Network • Whistle Audio Runtime
            </div>
            """
        )

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 7860))
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )

