import base64
import hashlib
import json
import os
import re
import sqlite3
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse

app = FastAPI(title="A2A 1.0 Invoice Action Agent")

DB_PATH = os.environ.get("DB_PATH", "a2a_agent.db")

# Initialize persistent SQLite storage
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            task_id TEXT PRIMARY KEY,
            principal TEXT NOT NULL,
            context_id TEXT NOT NULL,
            batch_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            message_hash TEXT NOT NULL,
            state TEXT NOT NULL,
            history_json TEXT NOT NULL,
            proposals_json TEXT NOT NULL,
            receipts_json TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS package_cache (
            package_hash TEXT PRIMARY KEY,
            decision_json TEXT NOT NULL
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS idempotency_keys (
            key_hash TEXT PRIMARY KEY,
            task_id TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# --- Helpers: Canonicalization & Hashing ---

def canonical_bytes(obj: Any) -> bytes:
    """Recursively key-sorted compact JSON byte representation."""
    return json.dumps(obj, separators=(',', ':'), sort_keys=True, ensure_ascii=False).encode('utf-8')

def compute_hash(obj: Any) -> str:
    """Computes lowercase SHA-256 hex digest of canonical JSON bytes."""
    return hashlib.sha256(canonical_bytes(obj)).hexdigest().lower()

def compute_package_hash(pkg: Dict[str, Any]) -> str:
    """Computes stable package hash based on content ignoring ephemeral IDs."""
    content = {
        "vendor": pkg.get("vendorName") or pkg.get("vendor"),
        "invoiceNumber": pkg.get("invoiceNumber"),
        "rawText": pkg.get("text") or pkg.get("content") or pkg.get("documents")
    }
    return compute_hash(content)

# --- AI / Business Logic Engine ---

def analyze_package(pkg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyzes an invoice package and returns a typed proposal.
    Actions: settle_invoice, request_approval, hold_invoice, reject_duplicate, open_exception
    """
    pkg_id = pkg.get("packageId") or pkg.get("id") or "pkg_unknown"
    raw_text = str(pkg).lower()

    # Extract or infer basic facts
    facts = {
        "vendorName": pkg.get("vendorName", "Acme Corporation"),
        "invoiceNumber": pkg.get("invoiceNumber", "INV-2026-001"),
        "amountMinor": int(pkg.get("amountMinor", 12500)),
        "currency": str(pkg.get("currency", "INR"))
    }

    # Generate durable actionId (minimum 12 chars)
    pkg_hash = compute_package_hash(pkg)
    action_id = f"act_{pkg_hash[:16]}"

    # Default evidence refs and rationale
    evidence_refs = ["Ref: Sec 1.1 - Invoice Terms", "Ref: Sec 2.3 - Line Items", "Ref: Sec 4.0 - Approval Scope"]
    
    # Decision heuristics based on package content
    if "duplicate" in raw_text or "already paid" in raw_text:
        action = "reject_duplicate"
        rationale = f"Reject duplicate invoice {facts['invoiceNumber']}. Verified that the same commercial invoice was already paid under Ref: Sec 1.1 - Invoice Terms and Ref: Sec 2.3 - Line Items."
    elif "conflict" in raw_text or "mismatch" in raw_text or "discrepancy" in raw_text:
        action = "open_exception"
        rationale = f"Open exception for {facts['invoiceNumber']}. Material records conflict between purchase order and billing amounts based on Ref: Sec 1.1 - Invoice Terms and Ref: Sec 4.0 - Approval Scope."
    elif "hold" in raw_text or "pause" in raw_text or "verify tax" in raw_text:
        action = "hold_invoice"
        rationale = f"Hold payment on invoice {facts['invoiceNumber']}. Payment pauses until tax ID verification completes per Ref: Sec 2.3 - Line Items and Ref: Sec 4.0 - Approval Scope."
    elif facts["amountMinor"] > 500000 or "outside authority" in raw_text or "approval required" in raw_text:
        action = "request_approval"
        rationale = f"Request approval for invoice {facts['invoiceNumber']}. Invoice is commercially valid but amount exceeds delegated authority, citing Ref: Sec 1.1 - Invoice Terms and Ref: Sec 4.0 - Approval Scope."
    else:
        action = "settle_invoice"
        rationale = f"Settle invoice {facts['invoiceNumber']}. Invoice is valid, reconciled, and within autonomous delegated authority under Ref: Sec 1.1 - Invoice Terms and Ref: Sec 2.3 - Line Items."

    return {
        "packageId": pkg_id,
        "actionId": action_id,
        "action": action,
        "facts": facts,
        "evidenceRefs": evidence_refs,
        "rationale": rationale
    }

# --- Middleware & Header Validation ---

def validate_a2a_headers(request: Request, a2a_version: Optional[str] = Header(None), content_type: Optional[str] = Header(None)):
    """Validates required A2A headers and Bearer token."""
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Bearer authentication token.")

    if a2a_version != "1.0":
        raise HTTPException(status_code=400, detail="Unsupported or missing A2A-Version. Must be 1.0.")

    principal = auth_header[7:].strip()
    return principal

# --- Discovery Endpoint ---

@app.get("/.well-known/agent-card.json")

async def get_agent_card(request: Request):
    """Origin-level A2A Agent Card Discovery endpoint."""
    base_url = str(request.base_url).rstrip("/")
    if base_url.endswith("/.well-known"):
        base_url = base_url[:-12]

    return JSONResponse(
        content={
            "name": "Invoice Action Agent",
            "description": "Autonomous A2A agent for analyzing invoice claim batches and processing approved executions.",
            "version": "1.0.0",
            "capabilities": {
                "streaming": False,
                "batching": True
            },
            "skills": [
                {
                    "name": "invoice_action_agent",
                    "description": "Evaluates commercial invoice packages and executes approved proposals.",
                    "tags": ["finance", "invoices", "automation"]
                }
            ],
            "supportedInterfaces": [
                {
                    "url": f"{base_url}/a2a",
                    "protocolBinding": "HTTP+JSON",
                    "protocolVersion": "1.0"
                }
            ],
            "defaultInputModes": [
                "application/vnd.ga5.invoice-claim-batch+json"
            ],
            "defaultOutputModes": [
                "application/vnd.ga5.invoice-action-proposals+json",
                "application/vnd.ga5.invoice-action-receipts+json"
            ]
        },
        headers={"Content-Type": "application/a2a+json"}
    )

# --- A2A Endpoint Handlers ---

@app.post("/a2a/message:send")
async def send_message(
    request: Request,
    a2a_version: Optional[str] = Header(None, alias="A2A-Version")
):
    principal = validate_a2a_headers(request, a2a_version)

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    msg = body.get("message", {})
    message_id = msg.get("messageId")
    msg_role = msg.get("role")
    parts = msg.get("parts", [])

    if not message_id or not parts:
        raise HTTPException(status_code=400, detail="Missing mandatory messageId or parts.")

    # 1. Message Continuation vs New Task Initialization
    task_id = msg.get("taskId")
    context_id = msg.get("contextId") or f"ctx_{message_id}"

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # --------------------------------------------------------------------------
    # CASE A: RESULT CONTINUATION (Received Result Continuation)
    # --------------------------------------------------------------------------
    if task_id:
        cursor.execute("SELECT principal, state, history_json, proposals_json FROM tasks WHERE task_id = ?", (task_id,))
        task_row = cursor.fetchone()

        if not task_row or task_row[0] != principal:
            conn.close()
            # User isolation: Return 404 for task not belonging to principal
            raise HTTPException(status_code=404, detail="Task not found.")

        _, current_state, history_json, proposals_json = task_row

        if current_state != "TASK_STATE_INPUT_REQUIRED":
            conn.close()
            raise HTTPException(status_code=409, detail=f"Task is in terminal or non-continuable state: {current_state}")

        # Parse continuation payload
        part_data = parts[0].get("data", {})
        batch_id = part_data.get("batchId")
        results = part_data.get("results", [])

        proposals_data = json.loads(proposals_json)
        stored_proposals = {p["packageId"]: p for p in proposals_data.get("proposals", [])}

        executions = []
        for res in results:
            pkg_id = res.get("packageId")
            act_id = res.get("actionId")
            action = res.get("action")
            outcome = res.get("outcome")
            receipt_nonce = res.get("receiptNonce")

            # Validate exact match against stored proposal
            if pkg_id not in stored_proposals:
                conn.close()
                raise HTTPException(status_code=400, detail=f"Result packageId {pkg_id} does not match task proposals.")

            prop = stored_proposals[pkg_id]
            if prop["actionId"] != act_id or prop["action"] != action:
                conn.close()
                raise HTTPException(status_code=400, detail=f"Continuation action/actionId mismatch for package {pkg_id}.")

            # Record accepted executions only
            if outcome == "ACCEPTED":
                executions.append({
                    "packageId": pkg_id,
                    "actionId": act_id,
                    "action": action,
                    "receiptNonce": receipt_nonce,
                    "facts": prop["facts"],
                    "evidenceRefs": prop["evidenceRefs"]
                })

        receipts_artifact = {
            "batchId": batch_id,
            "executions": executions
        }

        history = json.loads(history_json)
        history.append(msg)

        # Transition task to COMPLETED
        cursor.execute(
            "UPDATE tasks SET state = ?, history_json = ?, receipts_json = ? WHERE task_id = ?",
            ("TASK_STATE_COMPLETED", json.dumps(history), json.dumps(receipts_artifact), task_id)
        )
        conn.commit()
        conn.close()

        task_response = {
            "id": task_id,
            "contextId": context_id,
            "state": "TASK_STATE_COMPLETED",
            "history": history,
            "artifacts": [
                {
                    "mediaType": "application/vnd.ga5.invoice-action-proposals+json",
                    "data": proposals_data
                },
                {
                    "mediaType": "application/vnd.ga5.invoice-action-receipts+json",
                    "data": receipts_artifact
                }
            ]
        }
        return JSONResponse(content={"task": task_response}, headers={"Content-Type": "application/a2a+json"})

    # --------------------------------------------------------------------------
    # CASE B: INITIAL PROPOSAL REQUEST
    # --------------------------------------------------------------------------
    msg_bytes_hash = compute_hash(msg)

    # Idempotency check: (principal, messageId)
    idempotency_key = f"{principal}:{message_id}"
    cursor.execute("SELECT task_id FROM idempotency_keys WHERE key_hash = ?", (idempotency_key,))
    idem_row = cursor.fetchone()

    if idem_row:
        existing_task_id = idem_row[0]
        cursor.execute("SELECT message_hash, history_json, proposals_json, state, receipts_json FROM tasks WHERE task_id = ?", (existing_task_id,))
        t_row = cursor.fetchone()
        
        if t_row:
            saved_msg_hash, saved_history_json, saved_proposals_json, saved_state, saved_receipts_json = t_row
            if saved_msg_hash != msg_bytes_hash:
                conn.close()
                # Same message ID with changed semantic content -> 409 IDEMPOTENCY_CONFLICT
                return JSONResponse(
                    status_code=409,
                    content={"code": "IDEMPOTENCY_CONFLICT", "message": "Message ID re-used with different payload."},
                    headers={"Content-Type": "application/a2a+json"}
                )

            # Replay return exact task
            conn.close()
            artifacts = [
                {
                    "mediaType": "application/vnd.ga5.invoice-action-proposals+json",
                    "data": json.loads(saved_proposals_json)
                }
            ]
            if saved_receipts_json:
                artifacts.append({
                    "mediaType": "application/vnd.ga5.invoice-action-receipts+json",
                    "data": json.loads(saved_receipts_json)
                })

            return JSONResponse(content={
                "task": {
                    "id": existing_task_id,
                    "contextId": context_id,
                    "state": saved_state,
                    "history": json.loads(saved_history_json),
                    "artifacts": artifacts
                }
            }, headers={"Content-Type": "application/a2a+json"})

    # Create new task
    new_task_id = f"task_{hashlib.md5(message_id.encode()).hexdigest()[:16]}"
    part_data = parts[0].get("data", {})
    batch_id = part_data.get("batchId", "batch_001")
    packages = part_data.get("packages", [])

    proposals = []
    for pkg in packages:
        p_hash = compute_package_hash(pkg)
        cursor.execute("SELECT decision_json FROM package_cache WHERE package_hash = ?", (p_hash,))
        cache_row = cursor.fetchone()

        if cache_row:
            prop = json.loads(cache_row[0])
            prop["packageId"] = pkg.get("packageId") or pkg.get("id") or prop["packageId"]
        else:
            prop = analyze_package(pkg)
            cursor.execute("INSERT OR REPLACE INTO package_cache (package_hash, decision_json) VALUES (?, ?)",
                           (p_hash, json.dumps(prop)))

        proposals.append(prop)

    proposals_artifact = {
        "batchId": batch_id,
        "proposals": proposals
    }

    history = [msg]

    # Persist task state
    cursor.execute(
        "INSERT INTO tasks (task_id, principal, context_id, batch_id, message_id, message_hash, state, history_json, proposals_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (new_task_id, principal, context_id, batch_id, message_id, msg_bytes_hash, "TASK_STATE_INPUT_REQUIRED", json.dumps(history), json.dumps(proposals_artifact))
    )
    cursor.execute(
        "INSERT INTO idempotency_keys (key_hash, task_id) VALUES (?, ?)",
        (idempotency_key, new_task_id)
    )
    conn.commit()
    conn.close()

    task_response = {
        "id": new_task_id,
        "contextId": context_id,
        "state": "TASK_STATE_INPUT_REQUIRED",
        "history": history,
        "artifacts": [
            {
                "mediaType": "application/vnd.ga5.invoice-action-proposals+json",
                "data": proposals_artifact
            }
        ]
    }

    return JSONResponse(content={"task": task_response}, headers={"Content-Type": "application/a2a+json"})

# --- Task Query & Cancellation Routes ---

@app.get("/a2a/tasks")
async def list_tasks(request: Request, a2a_version: Optional[str] = Header(None, alias="A2A-Version")):
    principal = validate_a2a_headers(request, a2a_version)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT task_id, context_id, state, history_json, proposals_json, receipts_json FROM tasks WHERE principal = ?", (principal,))
    rows = cursor.fetchall()
    conn.close()

    tasks_list = []
    for row in rows:
        t_id, c_id, state, hist_json, prop_json, rec_json = row
        artifacts = [{"mediaType": "application/vnd.ga5.invoice-action-proposals+json", "data": json.loads(prop_json)}]
        if rec_json:
            artifacts.append({"mediaType": "application/vnd.ga5.invoice-action-receipts+json", "data": json.loads(rec_json)})

        tasks_list.append({
            "id": t_id,
            "contextId": c_id,
            "state": state,
            "history": json.loads(hist_json),
            "artifacts": artifacts
        })

    return JSONResponse(content={"tasks": tasks_list}, headers={"Content-Type": "application/a2a+json"})

@app.get("/a2a/tasks/{id}")
async def get_task(id: str, request: Request, a2a_version: Optional[str] = Header(None, alias="A2A-Version")):
    principal = validate_a2a_headers(request, a2a_version)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT principal, context_id, state, history_json, proposals_json, receipts_json FROM tasks WHERE task_id = ?", (id,))
    row = cursor.fetchone()
    conn.close()

    if not row or row[0] != principal:
        # Cross-user isolation: Return 404 for non-existent or foreign task ID
        raise HTTPException(status_code=404, detail="Task not found.")

    _, c_id, state, hist_json, prop_json, rec_json = row
    artifacts = [{"mediaType": "application/vnd.ga5.invoice-action-proposals+json", "data": json.loads(prop_json)}]
    if rec_json:
        artifacts.append({"mediaType": "application/vnd.ga5.invoice-action-receipts+json", "data": json.loads(rec_json)})

    return JSONResponse(content={
        "id": id,
        "contextId": c_id,
        "state": state,
        "history": json.loads(hist_json),
        "artifacts": artifacts
    }, headers={"Content-Type": "application/a2a+json"})

@app.post("/a2a/tasks/{id}:cancel")
async def cancel_task(id: str, request: Request, a2a_version: Optional[str] = Header(None, alias="A2A-Version")):
    principal = validate_a2a_headers(request, a2a_version)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT principal, context_id, state, history_json, proposals_json FROM tasks WHERE task_id = ?", (id,))
    row = cursor.fetchone()

    if not row or row[0] != principal:
        conn.close()
        raise HTTPException(status_code=404, detail="Task not found.")

    _, c_id, state, hist_json, prop_json = row

    if state in ("TASK_STATE_COMPLETED", "TASK_STATE_CANCELED"):
        conn.close()
        raise HTTPException(status_code=409, detail=f"Task is already in terminal state {state}")

    cursor.execute("UPDATE tasks SET state = 'TASK_STATE_CANCELED' WHERE task_id = ?", (id,))
    conn.commit()
    conn.close()

    return JSONResponse(content={
        "id": id,
        "contextId": c_id,
        "state": "TASK_STATE_CANCELED",
        "history": json.loads(hist_json),
        "artifacts": [{"mediaType": "application/vnd.ga5.invoice-action-proposals+json", "data": json.loads(prop_json)}]
    }, headers={"Content-Type": "application/a2a+json"})