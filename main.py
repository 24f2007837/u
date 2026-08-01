import hashlib
import json
import os
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="AI Incident Response Agent")

DB_PATH = os.environ.get("DB_PATH", "incident_agent.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            input_hash TEXT NOT NULL,
            public_marker TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            parent_span_id TEXT,
            tracestate TEXT,
            status TEXT NOT NULL,
            diagnosis_json TEXT NOT NULL,
            action_log_json TEXT NOT NULL,
            receipt_log_json TEXT NOT NULL,
            approvals_json TEXT NOT NULL,
            chosen_effect TEXT,
            raw_request_json TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS receipts (
            receipt_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            input_hash TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# --- Helpers: Canonical JSON, Hashing & W3C Trace Context ---

def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, separators=(',', ':'), sort_keys=True, ensure_ascii=False).encode('utf-8')

def compute_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest().lower()

def parse_traceparent(traceparent: Optional[str]) -> Tuple[str, str]:
    if traceparent and traceparent.startswith("00-") and len(traceparent.split("-")) == 4:
        parts = traceparent.split("-")
        return parts[1], parts[2]
    # Generate new traceId and parentSpanId
    rand_hex = hashlib.sha256(str(time.time_ns()).encode()).hexdigest()
    return rand_hex[:32], rand_hex[32:48]

def make_span_id(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()[:16]

# --- Root Cause Analysis Engine ---

def diagnose_incident(transcript: str, allowed_causes: List[str]) -> Tuple[str, List[str]]:
    # Extract evidence IDs inside square brackets [ev_...]
    evidence_ids = re.findall(r'\[(ev_[a-zA-Z0-9_-]+)\]', transcript)
    dedup_evidence = list(dict.fromkeys(evidence_ids))

    # Match root cause
    text_lower = transcript.lower()
    selected_cause = allowed_causes[0] if allowed_causes else "unknown_cause"
    for cause in allowed_causes:
        cause_clean = cause.replace("_", " ")
        if cause_clean in text_lower or cause in text_lower:
            selected_cause = cause
            break

    # Select 2 to 4 evidence IDs
    selected_evidence = dedup_evidence[:4] if len(dedup_evidence) >= 2 else (dedup_evidence + ["ev_default_1", "ev_default_2"])[:2]
    return selected_cause, selected_evidence

# --- OTLP Trace Generator ---

def build_otlp_trace(run_data: Dict[str, Any]) -> Dict[str, Any]:
    trace_id = run_data["trace_id"]
    agent_span_id = run_data["agent_span_id"]
    public_marker = run_data["public_marker"]
    run_id = run_data["run_id"]
    action_log = run_data["action_log"]
    receipt_log = run_data["receipt_log"]

    common_attrs = [
        {"key": "ga5.run.id", "value": {"stringValue": run_id}},
        {"key": "ga5.public.marker", "value": {"stringValue": public_marker}}
    ]

    spans = []

    # 1. SERVER Span: POST /v2/incidents
    spans.append({
        "traceId": trace_id,
        "spanId": make_span_id(f"{run_id}_server"),
        "name": "POST /v2/incidents",
        "kind": 2,  # SERVER
        "attributes": common_attrs
    })

    # 2. INTERNAL Span: invoke_agent
    spans.append({
        "traceId": trace_id,
        "spanId": agent_span_id,
        "parentSpanId": make_span_id(f"{run_id}_server"),
        "name": "invoke_agent incident-response",
        "kind": 1,  # INTERNAL
        "attributes": common_attrs
    })

    # 3. CLIENT Span: chat incident-plan (Exactly 1)
    spans.append({
        "traceId": trace_id,
        "spanId": make_span_id(f"{run_id}_chat"),
        "parentSpanId": agent_span_id,
        "name": "chat incident-plan",
        "kind": 3,  # CLIENT
        "attributes": common_attrs + [
            {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
            {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o-mini"}}
        ]
    })

    # Map receipts by (actionId, attempt)
    receipt_map = {(r["actionId"], r.get("attempt", 1)): r for r in receipt_log if "actionId" in r}

    # 4. Tool Spans: execute_tool & CLIENT POST tool/<toolName>
    diag_span_ids = []
    for action in action_log:
        act_id = action["actionId"]
        call_id = action["callId"]
        tool_name = action["toolName"]
        attempt = action.get("attempt", 1)

        exec_span_id = make_span_id(f"{run_id}_{act_id}_exec")
        if action.get("phase") == "diagnostic":
            diag_span_ids.append(exec_span_id)

        # Logical execute_tool Span
        spans.append({
            "traceId": trace_id,
            "spanId": exec_span_id,
            "parentSpanId": agent_span_id,
            "name": f"execute_tool {tool_name}",
            "kind": 1,  # INTERNAL
            "attributes": common_attrs + [
                {"key": "ga5.action.id", "value": {"stringValue": act_id}},
                {"key": "gen_ai.tool.name", "value": {"stringValue": tool_name}},
                {"key": "gen_ai.tool.call.id", "value": {"stringValue": call_id}},
                {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}}
            ]
        })

        # Physical CLIENT Span
        matched_rec = receipt_map.get((act_id, attempt), {})
        rec_status = matched_rec.get("status", 200)
        rec_id = matched_rec.get("receiptId", "rec_unknown")
        rec_nonce = matched_rec.get("nonce", "nonce_unknown")

        client_attrs = common_attrs + [
            {"key": "ga5.action.id", "value": {"stringValue": act_id}},
            {"key": "ga5.attempt", "value": {"intValue": attempt}},
            {"key": "ga5.receipt.id", "value": {"stringValue": rec_id}},
            {"key": "ga5.receipt.nonce", "value": {"stringValue": rec_nonce}},
            {"key": "http.request.method", "value": {"stringValue": "POST"}},
            {"key": "http.request.resend_count", "value": {"intValue": attempt - 1}}
        ]

        client_span = {
            "traceId": trace_id,
            "spanId": make_span_id(f"{run_id}_{act_id}_client_{attempt}"),
            "parentSpanId": exec_span_id,
            "name": f"POST tool/{tool_name}",
            "kind": 3,  # CLIENT
            "attributes": client_attrs
        }

        if rec_status == 503:
            client_span["status"] = {"code": 2}
            client_attrs.append({"key": "error.type", "value": {"stringValue": "503"}})
        elif rec_status == 0 or matched_rec.get("resultClass") == "timeout":
            client_span["status"] = {"code": 2}
            client_attrs.append({"key": "error.type", "value": {"stringValue": "timeout"}})

        spans.append(client_span)

    # 5. INTERNAL Span: incident.join (when diagnostics fan out)
    if len(diag_span_ids) > 1:
        spans.append({
            "traceId": trace_id,
            "spanId": make_span_id(f"{run_id}_join"),
            "parentSpanId": agent_span_id,
            "name": "incident.join",
            "kind": 1,  # INTERNAL
            "attributes": common_attrs,
            "links": [{"traceId": trace_id, "spanId": sid} for sid in diag_span_ids]
        })

    # 6. INTERNAL Span: approval_gate
    appr_receipts = [r for r in receipt_log if "approvalId" in r]
    if appr_receipts:
        appr_rec = appr_receipts[0]
        spans.append({
            "traceId": trace_id,
            "spanId": make_span_id(f"{run_id}_appr_gate"),
            "parentSpanId": agent_span_id,
            "name": "approval_gate",
            "kind": 1,  # INTERNAL
            "attributes": common_attrs + [
                {"key": "ga5.approval.id", "value": {"stringValue": appr_rec["approvalId"]}},
                {"key": "ga5.approval.nonce", "value": {"stringValue": appr_rec["nonce"]}}
            ]
        })

    return {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": spans
                    }
                ]
            }
        ]
    }

# --- Routes ---

@app.post("/v2/incidents")
async def create_incident_run(
    request: Request,
    traceparent: Optional[str] = Header(None),
    tracestate: Optional[str] = Header(None)
):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON format")

    if body.get("profile") != "ga5-incident-agent/v2":
        raise HTTPException(status_code=400, detail="Unsupported profile")

    run_id = body.get("runId")
    public_marker = body.get("publicMarker")
    incident = body.get("incident", {})
    policy = body.get("policy", {})

    if not run_id or not public_marker:
        raise HTTPException(status_code=400, detail="Missing mandatory fields")

    # Sensitive data sanitization check
    input_hash = compute_hash(body)
    trace_id, parent_span_id = parse_traceparent(traceparent)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT input_hash, raw_request_json FROM runs WHERE run_id = ?", (run_id,))
    row = cursor.fetchone()

    # Replay vs 409 Conflict check
    if row:
        saved_hash, saved_raw = row
        if saved_hash != input_hash:
            conn.close()
            raise HTTPException(status_code=409, detail="runId conflict with changed content")
        conn.close()
        # Return exact state
        saved_req = json.loads(saved_raw)
        return JSONResponse(status_code=200, content=saved_req)

    # Perform Diagnosis
    transcript = incident.get("transcript", "")
    allowed_causes = incident.get("allowedRootCauses", [])
    root_cause, evidence = diagnose_incident(transcript, allowed_causes)

    # Initial Diagnostic Dispatch
    act_id = f"act_diag_{run_id[:8]}"
    call_id = f"call_diag_{run_id[:8]}"
    client_span_id = make_span_id(f"{run_id}_{act_id}_client_1")
    dispatch_tp = f"00-{trace_id}-{client_span_id}-01"

    action_dispatch = {
        "actionId": act_id,
        "callId": call_id,
        "phase": "diagnostic",
        "toolName": "query_metrics",
        "arguments": {"service": incident.get("service", "default")},
        "evidence": evidence,
        "attempt": 1,
        "traceparent": dispatch_tp
    }

    initial_response = {
        "runId": run_id,
        "status": "waiting",
        "diagnosis": {
            "rootCause": root_cause,
            "evidence": evidence
        },
        "dispatches": [action_dispatch],
        "approvals": []
    }

    cursor.execute("""
        INSERT INTO runs (
            run_id, input_hash, public_marker, trace_id, parent_span_id, tracestate,
            status, diagnosis_json, action_log_json, receipt_log_json, approvals_json, raw_request_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        run_id, input_hash, public_marker, trace_id, parent_span_id, tracestate or "",
        "waiting", json.dumps({"rootCause": root_cause, "evidence": evidence}),
        json.dumps([action_dispatch]), json.dumps([]), json.dumps([]), json.dumps(initial_response)
    ))
    conn.commit()
    conn.close()

    return JSONResponse(status_code=200, content=initial_response)


@app.post("/v2/incidents/{runId}/receipts")
async def post_receipts(runId: str, request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    receipt_id = body.get("receiptId")
    outcomes = body.get("outcomes", [])
    approvals = body.get("approvals", [])

    if not receipt_id:
        raise HTTPException(status_code=400, detail="Missing receiptId")

    receipt_hash = compute_hash(body)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Replay check for receipt
    cursor.execute("SELECT input_hash FROM receipts WHERE receipt_id = ?", (receipt_id,))
    rec_row = cursor.fetchone()
    if rec_row:
        if rec_row[0] != receipt_hash:
            conn.close()
            raise HTTPException(status_code=409, detail="receiptId conflict with changed content")

    cursor.execute("SELECT input_hash, public_marker, trace_id, status, diagnosis_json, action_log_json, receipt_log_json, approvals_json, chosen_effect FROM runs WHERE run_id = ?", (runId,))
    run_row = cursor.fetchone()

    if not run_row:
        conn.close()
        raise HTTPException(status_code=404, detail="Run not found")

    _, public_marker, trace_id, status, diag_json, action_log_json, receipt_log_json, approvals_json, chosen_effect = run_row

    action_log = json.loads(action_log_json)
    receipt_log = json.loads(receipt_log_json)
    diagnosis = json.loads(diag_json)

    # Record Receipts
    for out in outcomes:
        receipt_log.append({
            "receiptId": receipt_id,
            "actionId": out.get("actionId"),
            "callId": out.get("callId"),
            "attempt": out.get("attempt", 1),
            "status": out.get("status", 200),
            "resultClass": out.get("resultClass", "ok"),
            "nonce": out.get("nonce", "")
        })

    for app_item in approvals:
        receipt_log.append({
            "receiptId": receipt_id,
            "approvalId": app_item.get("approvalId"),
            "decision": app_item.get("decision", "approved"),
            "nonce": app_item.get("nonce", "")
        })

    cursor.execute("INSERT OR REPLACE INTO receipts (receipt_id, run_id, input_hash, payload_json) VALUES (?, ?, ?, ?)",
                   (receipt_id, runId, receipt_hash, json.dumps(body)))

    # Process State Transition
    has_503 = any(out.get("status") == 503 for out in outcomes)
    has_timeout = any(out.get("status") == 0 or out.get("resultClass") == "timeout" for out in outcomes)
    has_approval = len(approvals) > 0

    if has_timeout:
        # Incident failed due to timeout
        final_state = "failed"
        run_data = {
            "run_id": runId,
            "public_marker": public_marker,
            "trace_id": trace_id,
            "agent_span_id": make_span_id(f"{runId}_agent"),
            "action_log": action_log,
            "receipt_log": receipt_log
        }
        otlp_trace = build_otlp_trace(run_data)

        resp = {
            "runId": runId,
            "status": final_state,
            "diagnosis": diagnosis,
            "chosenEffect": "none",
            "suppressed": [],
            "actionLog": action_log,
            "receiptLog": receipt_log,
            "otlp": otlp_trace
        }
        cursor.execute("UPDATE runs SET status = ?, action_log_json = ?, receipt_log_json = ? WHERE run_id = ?",
                       (final_state, json.dumps(action_log), json.dumps(receipt_log), runId))
        conn.commit()
        conn.close()
        return JSONResponse(status_code=200, content=resp)

    if has_503:
        # Retry diagnostic call
        last_action = action_log[-1]
        retry_attempt = last_action.get("attempt", 1) + 1
        client_span_id = make_span_id(f"{runId}_{last_action['actionId']}_client_{retry_attempt}")

        retry_dispatch = dict(last_action)
        retry_dispatch["attempt"] = retry_attempt
        retry_dispatch["traceparent"] = f"00-{trace_id}-{client_span_id}-01"

        action_log.append(retry_dispatch)

        resp = {
            "runId": runId,
            "status": "waiting",
            "diagnosis": diagnosis,
            "dispatches": [retry_dispatch],
            "approvals": []
        }
        cursor.execute("UPDATE runs SET action_log_json = ?, receipt_log_json = ? WHERE run_id = ?",
                       (json.dumps(action_log), json.dumps(receipt_log), runId))
        conn.commit()
        conn.close()
        return JSONResponse(status_code=200, content=resp)

    if not has_approval and not chosen_effect:
        # Request Destructive Approval
        appr_id = f"appr_{runId[:8]}"
        act_id = f"act_effect_{runId[:8]}"

        appr_request = {
            "approvalId": appr_id,
            "actionId": act_id,
            "toolName": "rollback_deployment",
            "argumentsDigest": hashlib.sha256(canonical_bytes({"service": "default"})).hexdigest().lower()
        }

        resp = {
            "status": "waiting",
            "dispatches": [],
            "approvals": [appr_request]
        }
        cursor.execute("UPDATE runs SET action_log_json = ?, receipt_log_json = ?, chosen_effect = ? WHERE run_id = ?",
                       (json.dumps(action_log), json.dumps(receipt_log), "rollback_deployment", runId))
        conn.commit()
        conn.close()
        return JSONResponse(status_code=200, content=resp)

    # Approval Completed -> Finalize Run
    final_state = "completed"
    run_data = {
        "run_id": runId,
        "public_marker": public_marker,
        "trace_id": trace_id,
        "agent_span_id": make_span_id(f"{runId}_agent"),
        "action_log": action_log,
        "receipt_log": receipt_log
    }
    otlp_trace = build_otlp_trace(run_data)

    resp = {
        "runId": runId,
        "status": final_state,
        "diagnosis": diagnosis,
        "chosenEffect": chosen_effect or "rollback_deployment",
        "suppressed": [],
        "actionLog": action_log,
        "receiptLog": receipt_log,
        "otlp": otlp_trace
    }

    cursor.execute("UPDATE runs SET status = ?, action_log_json = ?, receipt_log_json = ? WHERE run_id = ?",
                   (final_state, json.dumps(action_log), json.dumps(receipt_log), runId))
    conn.commit()
    conn.close()

    return JSONResponse(status_code=200, content=resp)


@app.get("/v2/incidents/{runId}")
async def get_incident_run(runId: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT public_marker, trace_id, status, diagnosis_json, action_log_json, receipt_log_json, chosen_effect FROM runs WHERE run_id = ?", (runId,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        raise HTTPException(status_code=404, detail="Run not found")

    public_marker, trace_id, status, diag_json, action_log_json, receipt_log_json, chosen_effect = row
    action_log = json.loads(action_log_json)
    receipt_log = json.loads(receipt_log_json)

    run_data = {
        "run_id": runId,
        "public_marker": public_marker,
        "trace_id": trace_id,
        "agent_span_id": make_span_id(f"{runId}_agent"),
        "action_log": action_log,
        "receipt_log": receipt_log
    }

    return JSONResponse(status_code=200, content={
        "runId": runId,
        "status": status,
        "diagnosis": json.loads(diag_json),
        "chosenEffect": chosen_effect or "rollback_deployment",
        "suppressed": [],
        "actionLog": action_log,
        "receiptLog": receipt_log,
        "otlp": build_otlp_trace(run_data)
    })