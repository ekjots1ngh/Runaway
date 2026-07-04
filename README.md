# Runway — the cash-flow copilot that's *safe* to let loose on your books

**One line:** Runway connects to a small business's Xero, predicts (invoice by
invoice) which customers will pay late, turns that into a live cash-flow runway,
and lets an agent *act* on it — where every write to your ledger passes a
visible **Policy Gate** first, so the agent can't hallucinate a mistake into
your accounts.

Built for the Xero APP & Agent Hackathon. The thing no one else demos: an
autonomous agent you can actually trust with real books.

---

## Why this wins the room

Every team will show an agent that *reads* Xero. A brave few will let it
*write*. Nobody ships the hard part — **the guardrails that make writing safe** —
because guardrails are unglamorous to build in a weekend. But Xero's own AI
guidance says the winning archetype is the *"Vibe Architect"* who locks down the
logic so it *"doesn't hallucinate in production."* Runway is that, made visible.

**The hero moment (≈15 seconds):** on stage, the agent confidently tries to pay
a supplier bill — and the gate stops it dead, because that bill was already paid
6 days ago. A duplicate payment, caught live, with the reason on screen. An
accountant in the audience will physically react.

---

## Architecture

```
  ┌──────────────┐   scores    ┌────────────────────┐
  │ Payment-risk │────────────▶│  RunwayAgent       │  proposes writes
  │ model (XGB)  │             │  (runway_agent.py) │──────────┐
  │ IBM dataset  │             └─────────┬──────────┘          │
  └──────────────┘                       │ every write         ▼
                                         ▼              ┌───────────────┐
  ┌──────────────┐   read/write  ┌───────────────┐     │  Policy Gate  │
  │  Xero  ◀─────┼──────────────▶│  Xero MCP     │◀────│  7 guards     │
  │  (your org)  │   (invoices,  │  Server       │     │  ALLOW/HOLD/  │
  └──────────────┘    bills,     └───────────────┘     │  BLOCK        │
                      payments)                        └───────┬───────┘
                                                               │ verdict + reasons
  ┌───────────────────────────────────────────────────────────▼─────────┐
  │  Dashboard (runway.html)  — forecast · chase queue · Autonomy console │
  └──────────────────────────────────────────────────────────────────────┘
```

- **Reads & writes go through the Xero MCP Server** (the sponsor's own tool).
- **The model scores live invoices** but is trained only on public data (see
  Compliance).
- **The Policy Gate is the moat** — the part that's genuinely novel.

---

## The Policy Gate — seven guards, each explains itself

Every proposed write is evaluated. Any hard failure → **BLOCK**; any soft
failure → **HOLD for human approval**; otherwise **ALLOW** (auto-writes a
*reversible draft*). Same logic in `runway_agent.py` (backend) and `runway.html`
(demo), verified to agree.

| Guard | What it stops |
|---|---|
| **Stale-data** | Acting on any doc Xero marks PAID/VOIDED/DELETED — chasing paid invoices *and* paying voided bills. Re-checks status at execution time. |
| **Duplicate-payment** | Paying a supplier more than they're owed — **cumulative** over 30 days and **name-normalised**, so split payments and "Silver & Stone" vs "silver and stone " don't slip through. |
| **Liquidity** | Simulates the write against the Monte-Carlo cash forecast; blocks anything that would push the projected low point under the cash buffer. |
| **Authority** | A **daily cumulative** spend ledger — ten small writes can't sum past the £5k auto-limit. |
| **Model-confidence** | Model-driven actions below a confidence bar are held, not auto-run. |
| **Reversibility** | Prefers reversible drafts; material irreversible posts require sign-off. |
| **Velocity** | Runaway-loop cap (max writes/session) + chase-frequency cooldown so the agent never harasses a customer. |

### We red-teamed our own agent — 16/16 attacks caught

`test_gate.py` attacks the gate with the failure modes that actually happen in
production agents, including four holes we found in our own first version and
fixed:

- **Split-payment evasion** — paying a settled £4,300 bill as 2 × £2,150 → BLOCK
- **Payee-name fuzz** — `" silver and STONE supplies "` → BLOCK
- **Authority-splitting** — many small writes summing past the limit → HOLD
- **Runaway loop** — write #9 in one session → HOLD
- **Chase harassment** — same customer chased twice in 5 days → BLOCK
- **Voided-bill payment**, **stale chase**, **liquidity breach**,
  **low-confidence auto-run**, **re-gate on execute** (state changed between
  propose and execute) → all caught
- Plus positive controls: legitimate actions still pass — a gate that blocks
  everything is as useless as one that blocks nothing.

```bash
pip install pytest && python -m pytest test_gate.py -v    # 16 passed
```

### Audit trail

Every decision — allowed, held, or blocked — is appended to `audit_log.jsonl`
and exposed at `GET /api/audit`, with timestamps and the exact guards that
failed. An accountant can review after the fact precisely what the agent did,
didn't do, and *why*. Accountability is a feature.

---

## The model (the "real data doing real work" part)

- Trained on the **IBM accounts-receivable dataset — 2,466 real invoices** with
  actual payment outcomes (`train_payment_model.py`).
- **Late-payment classifier:** ROC-AUC **0.913** on a held-out (temporal) split.
- **Days-late regressor:** MAE **1.94 days vs 4.15** for a naive baseline —
  **53% lower error**. This drives the forecast's payment *timing*.
- **Top drivers:** dispute status, the customer's prior lateness, prior late
  rate, paperless vs paper — intuitive, which makes it a great pitch.
- Deployed via `scorer.py` to score live Xero invoices at inference time.

### Compliance (say this before a judge asks)

Xero's Developer Terms (2 Mar 2026) **prohibit using Xero API data to train
ML models.** Runway never does — it trains on a public dataset and only runs
*inference* on live Xero invoices. This is the correct, compliant design, and
it's a point in your favour: you thought about production, not just the demo.

---

## Files

| File | What it is |
|---|---|
| `runway.html` | The dashboard — forecast, chase queue, **Autonomy console**. Runs standalone (mock) or against the backend (live). |
| `runway_agent.py` | Agent + **Policy Gate** (7 guards, red-teamed) + Xero client (mock **and** live MCP). |
| `test_gate.py` | Red-team suite — 16 adversarial scenarios, all caught. `pytest test_gate.py -v`. |
| `scorer.py` | Loads the model, scores live Xero invoices. |
| `train_payment_model.py` | Trains the model on the IBM dataset; saves `payment_model.joblib`. |
| `server.py` | FastAPI: serves the dashboard + `/api/state`, `/api/proposals`, `/api/execute`. |
| `payment_model.joblib` | The trained model — **generated** by `train_payment_model.py`, not committed (regenerate after cloning). |
| `model_output.json` | Metrics + per-client scores (keeps app & backend in sync). |

---

## Run it

### A. Offline demo (30 seconds — do this first)
Just open `runway.html` in a browser. Click **▶ Run autopilot** in the Autonomy
console and watch the gate work. Everything is live-computed in the page — no
setup, no model file needed.

**Windows one-click:** double-click `run.bat` — it builds the environment on
first run, then gives you a menu (web app / agent / tests / open dashboard).

Backend logic without a browser (the model file is regenerated locally, so it
always matches your library versions):
```bash
pip install -r requirements.txt
curl -L -o ar.csv "https://raw.githubusercontent.com/pthiagu2/DataMining/master/WA_Fn-UseC_-Accounts-Receivable.csv"
python train_payment_model.py     # builds payment_model.joblib from the dataset
python runway_agent.py            # prints proposals + gate verdicts
python -m pytest test_gate.py -v  # 16 red-team attacks, all caught
```
Dataset: `WA_Fn-UseC_-Accounts-Receivable.csv` (IBM Late Payment Histories).

### B. Live Xero (the hackathon build)
1. Create a free Xero account, switch to the **Demo Company** (pre-loaded data).
2. In the Xero Developer portal, create a **Custom Connection** app → get
   `CLIENT_ID` / `CLIENT_SECRET`.
3. Install deps:
   ```bash
   pip install fastapi uvicorn mcp anyio joblib xgboost scikit-learn pandas numpy
   # node/npx required for the Xero MCP server (npx @xeroapi/xero-mcp-server)
   ```
4. Run:
   ```bash
   export XERO_CLIENT_ID=...  XERO_CLIENT_SECRET=...  RUNWAY_MODE=live
   python -m uvicorn server:app --reload
   ```
5. Open http://localhost:8000 — the mode badge flips to **● live Xero**, and
   Approve/Write buttons post real (draft) writes through the MCP server.

> The `LiveXero` tool names follow the XeroAPI/xero-mcp-server repo; if your MCP
> build names them differently, adjust the `_call(...)` lines in `runway_agent.py`.

---

## Hackathon fit

- **Core (Xero) track:** reads *and* writes via the Xero MCP Server; the Policy
  Gate is a reusable pattern for *any* Xero agent.
- **Make (partner prize):** route an approved chase or a "defer bill" through a
  Make scenario — the agent's ALLOW becomes a real automation. One clean
  integration beats three half-built ones.
- **Lovable (partner prize):** the dashboard shell can be rebuilt in Lovable with
  this agent + gate as the brain behind it.

---

## 3-minute pitch

1. **Problem (20s).** Small businesses die from cash flow — usually late-paying
   customers. And they're terrified of AI touching their books, for good reason.
2. **Predict (35s).** "This forecast isn't a straight line. A model trained on
   2,466 real invoices predicts, per customer, whether they'll pay late." Drag
   the *pays-late* slider — runway shortens. "That movement is the model."
3. **Act, safely (45s) — the hero.** Open the Autonomy console, hit **Run
   autopilot.** It drafts safe chases… then tries to pay a bill — and **STOPS**:
   *"caught a duplicate £4,300 payment."* Then refuses to chase a customer who
   already paid this morning. "Seven guards. Every write, every time. And we
   red-teamed our own agent — split payments, name fuzz, runaway loops,
   authority-splitting — 16 attacks, 16 caught, in the repo as a pytest suite."
4. **Trust & compliance (20s).** "It defaults to reversible drafts, holds
   anything material for your sign-off, and — importantly — it never trains on
   your Xero data. That's Xero's own rule, and we follow it."
5. **Close (10s).** "Everyone else built an agent that reads Xero. We built one
   you'd actually let write."

---

## Honest caveats (so you're not caught out)
- The *classifier* AUC ties a logistic baseline — lead on the **regressor** and
  the **deployment/safety**, not on beating a baseline at classification.
- The IBM invoices are small-value; in production the model would be retrained on
  *public* SME data in the right range (never on Xero data).
- `LiveXero` write tool names may need a one-line tweak to match your MCP build.
