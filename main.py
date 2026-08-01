from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="A2A 1.0 Invoice Action Agent")

# Define card payload helper
def generate_agent_card(request: Request) -> dict:
    # Compute base URL from host header / request URL
    host_url = str(request.base_url).rstrip("/")
    
    # Base URL for supported interfaces (e.g. https://your-app.onrender.com/a2a)
    base_interface_url = f"{host_url}/a2a" if not host_url.endswith("/a2a") else host_url

    return {
        "name": "Invoice Action Agent",
        "description": "Autonomous A2A 1.0 agent for invoice batch processing and execution.",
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
                "url": base_interface_url,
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
    }

# Bind to BOTH root origin and /a2a prefix to prevent 404s
@app.get("/.well-known/agent-card.json")
@app.get("/a2a/.well-known/agent-card.json")
async def get_agent_card(request: Request):
    card_data = generate_agent_card(request)
    return JSONResponse(
        status_code=200,
        content=card_data,
        headers={"Content-Type": "application/a2a+json"}
    )