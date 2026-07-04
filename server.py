"""
server.py — serves the Runway dashboard and exposes the agent + Policy Gate.

  RUNWAY_MODE=mock  python -m uvicorn server:app --reload      # offline demo
  RUNWAY_MODE=live  python -m uvicorn server:app --reload      # real Xero (MCP)

Live mode needs: XERO_CLIENT_ID, XERO_CLIENT_SECRET (custom connection),
node/npx (for @xeroapi/xero-mcp-server), and `pip install mcp anyio`.

Endpoints
  GET  /                -> the dashboard (runway.html)
  GET  /api/state       -> cash, forecast low point, scored receivables, bills
  GET  /api/proposals   -> agent proposals, each with its gate verdict
  POST /api/execute     -> {"index": n}  re-gates, then writes to Xero if safe
"""
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dataclasses import asdict

from runway_agent import build_agent, Action

app = FastAPI(title="Runway")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

agent = build_agent()
_cache = {"proposals": []}


@app.get("/")
def root():
    return FileResponse("runway.html")


@app.get("/api/state")
def state():
    s = agent.state
    return {
        "mode": os.environ.get("RUNWAY_MODE", "mock"),
        "cash": s["cash"],
        "forecast_low_point": agent._forecast_min(),
        "buffer": 3000,
        "receivables": [
            {"ref": r["ref"], "client": r.get("client", ""), "amount": r["amount"],
             "overdue": r["overdue"], "status": r.get("status", "AUTHORISED"),
             "score": r.get("score", {})}
            for r in s["receivables"]
        ],
        "bills": s["bills"],
    }


@app.get("/api/proposals")
def proposals():
    _cache["proposals"] = agent.propose()
    return [
        {"index": i, "action": asdict(a), "verdict": agent.gate.evaluate(a).to_dict()}
        for i, a in enumerate(_cache["proposals"])
    ]


class ExecReq(BaseModel):
    index: int


@app.post("/api/execute")
def execute(req: ExecReq):
    props = _cache["proposals"] or agent.propose()
    if not (0 <= req.index < len(props)):
        raise HTTPException(400, "bad index — GET /api/proposals first")
    result = agent.execute(props[req.index])   # re-gates internally before writing
    return result


@app.get("/api/audit")
def audit():
    """Append-only decision trail — what the agent did, didn't do, and why.
    This is the accountability layer: reviewable after the fact."""
    return agent.audit_log
