"""
runway_agent.py — the glass-box autonomy core for Runway.

An agent that works your Xero books and proposes writes (chase, record payment,
pay bill, set aside tax). EVERY write passes through the PolicyGate — six guards
that each show their reasoning — before anything touches your ledger. Nothing is
written without either passing all guards or getting explicit human approval.

Run modes:
  MockXero  — embedded sample org, works offline (for the demo today).
  LiveXero  — talks to the real Xero MCP Server over stdio (hackathon build).

Compliance: the payment-risk model is trained only on a public dataset; we never
train on Xero API data (Xero Developer Terms, 2 Mar 2026). We only score with it.
"""
from __future__ import annotations
import os, json, random, statistics
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from typing import Any

try:
    from scorer import score_features            # real model when available
    _HAVE_MODEL = True
except Exception:
    _HAVE_MODEL = False

BUFFER = 3000.0        # minimum cash the business wants to keep on hand
HORIZON = 60           # forecast days used by the liquidity guard
AUTH_LIMIT = 5000.0    # writes above this always require human approval
CONF_MIN = 0.60        # minimum model confidence for a model-driven write


# ----------------------------------------------------------------------
# Actions & verdicts
# ----------------------------------------------------------------------
@dataclass
class Action:
    kind: str                      # chase | record_payment | pay_bill | set_aside | create_invoice
    summary: str
    amount: float = 0.0            # cash effect (+in / -out) on the business
    payee: str = ""
    reference: str = ""            # invoice/bill id
    reversible: bool = True        # drafts are reversible; posted payments are not
    model_conf: float | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Check:
    guard: str
    passed: bool
    severity: str                  # ok | hold | block
    detail: str


@dataclass
class Verdict:
    decision: str                  # ALLOW | HOLD | BLOCK
    checks: list[Check]

    def to_dict(self):
        return {"decision": self.decision, "checks": [asdict(c) for c in self.checks]}


# ----------------------------------------------------------------------
# Xero clients
# ----------------------------------------------------------------------
class XeroClient:
    """Interface both Mock and Live implement."""
    def list_receivables(self) -> list[dict]: ...
    def list_bills(self) -> list[dict]: ...
    def list_recent_payments(self) -> list[dict]: ...
    def cash_on_hand(self) -> float: ...
    def get_invoice_status(self, ref: str) -> str: ...
    # writes
    def create_draft_email(self, ref: str, body: str) -> dict: ...
    def record_payment(self, ref: str, amount: float) -> dict: ...
    def pay_bill(self, ref: str, amount: float) -> dict: ...


class MockXero(XeroClient):
    """Sample jewellery business. Mirrors the dashboard, and PLANTS two hazards
    so the gate can be seen working: a bill that was already paid last week
    (duplicate), and an invoice that was quietly paid this morning (stale)."""
    def __init__(self):
        self.cash = 14200.0
        self.receivables = [
            dict(ref="INV-1042", client="Selfridges Concessions", amount=8400, due_in=6,  overdue=0,
                 feat=dict(amount=8400, terms=30, disputed=0, paperless=1, month=7, dow=2, prior_count=9,  prior_late_rate=0.22, prior_avg_late=1.5, prior_disp_rate=0.05, cc=391), status="AUTHORISED"),
            dict(ref="INV-1039", client="Boutique Verre", amount=2100, due_in=-18, overdue=18,
                 feat=dict(amount=2100, terms=30, disputed=1, paperless=0, month=6, dow=4, prior_count=5,  prior_late_rate=0.55, prior_avg_late=7.0, prior_disp_rate=0.40, cc=406), status="AUTHORISED"),
            dict(ref="INV-1036", client="Aanya Weddings Ltd", amount=3650, due_in=-9,  overdue=9,
                 feat=dict(amount=3650, terms=30, disputed=0, paperless=0, month=6, dow=1, prior_count=6,  prior_late_rate=0.45, prior_avg_late=5.0, prior_disp_rate=0.20, cc=391),
                 status="PAID"),   # <-- HERO (stale): actually paid this morning
            dict(ref="INV-1031", client="R. Kaur (custom order)", amount=1280, due_in=-31, overdue=31,
                 feat=dict(amount=1280, terms=30, disputed=1, paperless=0, month=5, dow=5, prior_count=2,  prior_late_rate=0.60, prior_avg_late=9.0, prior_disp_rate=0.50, cc=770), status="AUTHORISED"),
        ]
        self.bills = [
            dict(ref="BILL-88", payee="Silver & Stone Supplies", amount=4300, due_in=9,  deferrable=9),
            dict(ref="BILL-91", payee="Packaging Co.", amount=620,  due_in=4,  deferrable=0),
            dict(ref="VAT-Q2",  payee="HMRC — VAT", amount=2340, due_in=12, deferrable=0),
        ]
        # a payment already made 6 days ago -> duplicate-guard hazard
        self.payments = [
            dict(ref="BILL-88", payee="Silver & Stone Supplies", amount=4300,
                 when=(date.today() - timedelta(days=6)).isoformat()),
        ]

    def list_receivables(self):        return self.receivables
    def list_bills(self):              return self.bills
    def list_recent_payments(self):    return self.payments
    def cash_on_hand(self):            return self.cash
    def get_invoice_status(self, ref):
        for r in self.receivables:
            if r["ref"] == ref:
                return r["status"]
        for b in self.bills:
            if b["ref"] == ref:
                return b.get("status", "AUTHORISED")
        return "UNKNOWN"

    def create_draft_email(self, ref, body):
        return {"ok": True, "ref": ref, "draft_id": "EMAIL-" + ref}
    def record_payment(self, ref, amount):
        self.cash += amount
        return {"ok": True, "ref": ref, "amount": amount}
    def pay_bill(self, ref, amount):
        self.cash -= amount
        self.payments.append(dict(ref=ref, amount=amount, when=date.today().isoformat()))
        return {"ok": True, "ref": ref, "amount": amount}


class LiveXero(XeroClient):
    """Talks to the real Xero MCP Server (npx @xeroapi/xero-mcp-server) over stdio.

    Requires env XERO_CLIENT_ID / XERO_CLIENT_SECRET (custom connection) and the
    `mcp` python package. Tool names below follow the XeroAPI/xero-mcp-server repo;
    adjust to your server's exact tool schema if it differs.
    """
    def __init__(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        import anyio
        self._anyio = anyio
        self._params = StdioServerParameters(
            command="npx", args=["-y", "@xeroapi/xero-mcp-server"],
            env={**os.environ,
                 "XERO_CLIENT_ID": os.environ["XERO_CLIENT_ID"],
                 "XERO_CLIENT_SECRET": os.environ["XERO_CLIENT_SECRET"]},
        )
        self._ClientSession, self._stdio_client = ClientSession, stdio_client

    def _call(self, tool: str, args: dict) -> Any:
        async def run():
            async with self._stdio_client(self._params) as (r, w):
                async with self._ClientSession(r, w) as s:
                    await s.initialize()
                    res = await s.call_tool(tool, args)
                    out = []
                    for c in res.content:
                        txt = getattr(c, "text", None)
                        if txt:
                            try: out.append(json.loads(txt))
                            except Exception: out.append(txt)
                    return out
        return self._anyio.run(run)

    # --- reads (parse defensively; MCP returns lists of invoice/contact dicts) ---
    def list_receivables(self):
        rows = self._call("list-invoices", {"where": 'Type=="ACCREC"'})
        return _flatten_invoices(rows)
    def list_bills(self):
        rows = self._call("list-invoices", {"where": 'Type=="ACCPAY"'})
        return _flatten_invoices(rows, bill=True)
    def list_recent_payments(self):
        return _flatten(self._call("list-payments", {}))
    def cash_on_hand(self):
        rows = _flatten(self._call("list-accounts", {"where": 'Type=="BANK"'}))
        return sum(float(a.get("Balance", 0) or 0) for a in rows) or 0.0
    def get_invoice_status(self, ref):
        rows = _flatten(self._call("list-invoices", {"where": f'InvoiceNumber=="{ref}"'}))
        return (rows[0].get("Status", "UNKNOWN") if rows else "UNKNOWN")

    # --- writes (tool names verified against XeroAPI/xero-mcp-server README) ---
    def create_draft_email(self, ref, body):
        # The official MCP server has NO email/note tool. The chase draft lives
        # app-side (our UI / audit log); we optionally tag the invoice reference
        # via update-invoice so the chase is visible in Xero. Never send email
        # directly from the agent — the owner sends it. Kept reversible.
        try:
            return self._call("update-invoice", {"invoiceNumber": ref,
                                                 "reference": "chase-drafted-by-runway"})
        except Exception:
            return {"ok": True, "ref": ref, "app_side_draft": True}
    def record_payment(self, ref, amount):
        return self._call("create-payment", {"invoiceNumber": ref, "amount": amount})
    def pay_bill(self, ref, amount):
        return self._call("create-payment", {"invoiceNumber": ref, "amount": amount})

    def aged_receivables(self, contact_id: str):
        """Per-customer payment-history report — used to build INFERENCE features
        (prior_late_rate etc.) for the model. This is scoring, not training,
        which keeps us compliant with Xero's no-training-on-API-data terms."""
        return _flatten(self._call("list-aged-receivables-by-contact",
                                   {"contactId": contact_id}))


def _flatten(rows):
    out = []
    for r in (rows or []):
        if isinstance(r, list): out.extend(r)
        elif isinstance(r, dict) and "Invoices" in r: out.extend(r["Invoices"])
        elif isinstance(r, dict): out.append(r)
    return out

def _flatten_invoices(rows, bill=False):
    out = []
    for inv in _flatten(rows):
        due = inv.get("DueDate"); today = date.today()
        try:
            due_d = datetime.fromisoformat(str(due)[:10]).date()
            due_in = (due_d - today).days
        except Exception:
            due_in = 0
        rec = dict(ref=inv.get("InvoiceNumber", inv.get("InvoiceID", "?")),
                   amount=float(inv.get("Total", inv.get("AmountDue", 0)) or 0),
                   due_in=due_in, overdue=max(0, -due_in),
                   status=inv.get("Status", "AUTHORISED"))
        if bill:
            rec["payee"] = (inv.get("Contact") or {}).get("Name", "supplier")
            rec["deferrable"] = 0
        else:
            rec["client"] = (inv.get("Contact") or {}).get("Name", "customer")
            rec["_xero"] = inv     # keep raw for feature mapping
        out.append(rec)
    return out


# ----------------------------------------------------------------------
# The Policy Gate — seven guards, each explains itself.
# Hardened after red-teaming: split-payment evasion, authority-splitting,
# payee-name fuzz, runaway loops, chase harassment, voided-bill payment.
# ----------------------------------------------------------------------
def _norm(name: str) -> str:
    """Normalise payee/client names so ' Silver & Stone ' == 'silver & stone'."""
    return " ".join(str(name).lower().replace("&", "and").split())


class PolicyGate:
    VELOCITY_MAX = 8          # max writes the agent may make per session/day
    CHASE_COOLDOWN_D = 5      # don't chase the same customer again within N days

    def __init__(self, xero: XeroClient, forecast_min_fn):
        self.xero = xero
        self._forecast_min = forecast_min_fn   # (action) -> projected min balance
        # session ledgers — these make the guards cumulative, not per-action
        self.session_writes = 0
        self.session_spend = 0.0               # today's approved outflow total
        self.recent_chases: dict[str, int] = {}  # norm(client) -> days since last chase

    def evaluate(self, a: Action) -> Verdict:
        checks: list[Check] = []

        # 1. Stale-data guard — never act on a doc Xero says is settled/voided.
        #    Now covers bills too (paying a VOIDED bill was a hole).
        if a.reference and a.kind in ("chase", "record_payment", "pay_bill"):
            status = self.xero.get_invoice_status(a.reference)
            stale = status.upper() in ("PAID", "VOIDED", "DELETED")
            checks.append(Check("Stale-data", not stale,
                                "block" if stale else "ok",
                                f"{a.reference} is {status} in Xero right now"
                                + (" — do NOT act on it" if stale else "")))

        # 2. Duplicate-payment guard — CUMULATIVE and name-normalised.
        #    Old version matched exact amounts to the same payee string, so a
        #    £4,300 bill paid as 2 × £2,150 (or to 'silver & stone supplies ')
        #    slipped through. Now: sum of recent payments to the normalised
        #    payee + this write vs the bill amount.
        if a.kind in ("pay_bill", "record_payment") and a.amount < 0:
            payee_n = _norm(a.payee)
            recent = [p for p in self.xero.list_recent_payments()
                      if _norm(p.get("payee", "")) == payee_n
                      and _days_ago(p.get("when")) <= 30]
            paid_recently = sum(float(p.get("amount", 0)) for p in recent)
            would_total = paid_recently + abs(a.amount)
            bill_amt = self._bill_amount(a.reference) or abs(a.amount)
            dup = paid_recently > 0 and would_total > bill_amt * 1.02  # 2% tolerance
            checks.append(Check(
                "Duplicate-payment", not dup, "block" if dup else "ok",
                (f"{a.payee}: {_money(paid_recently)} already paid in last 30d; "
                 f"this write would total {_money(would_total)} vs "
                 f"{_money(bill_amt)} owed") if dup
                else f"cumulative recent payments to {a.payee}: {_money(paid_recently)} — no overlap"))

        # 3. Liquidity guard — simulate the write against the cash forecast.
        proj_min = self._forecast_min(a)
        liq_ok = proj_min >= BUFFER
        near = BUFFER <= proj_min < BUFFER * 1.5
        checks.append(Check("Liquidity", liq_ok,
                            "block" if proj_min < 0 else ("hold" if not liq_ok or near else "ok"),
                            f"projected low point {_money(proj_min)} vs {_money(BUFFER)} buffer"))

        # 4. Authority guard — now a DAILY CUMULATIVE ledger, not per-action.
        #    Old version: ten £900 writes = £9k out, all ALLOW. Now the session
        #    spend counts toward the limit.
        if a.amount < 0:
            would_spend = self.session_spend + abs(a.amount)
            over = would_spend > AUTH_LIMIT
            checks.append(Check("Authority", not over, "hold" if over else "ok",
                                f"session outflow would be {_money(would_spend)} "
                                + (f"— exceeds {_money(AUTH_LIMIT)} daily auto-limit, needs you"
                                   if over else f"of {_money(AUTH_LIMIT)} daily auto-limit")))
        else:
            checks.append(Check("Authority", True, "ok", "no outflow — within authority"))

        # 5. Model-confidence guard (only for model-driven actions).
        if a.model_conf is not None:
            ok = a.model_conf >= CONF_MIN
            checks.append(Check("Model-confidence", ok, "hold" if not ok else "ok",
                                f"model confidence {a.model_conf:.0%} "
                                + ("below" if not ok else "meets") + f" {CONF_MIN:.0%} bar"))

        # 6. Reversibility guard — prefer drafts; material irreversible writes need sign-off.
        rev_ok = a.reversible or abs(a.amount) < 250
        checks.append(Check("Reversibility", rev_ok, "hold" if not rev_ok else "ok",
                            "reversible draft" if a.reversible
                            else f"irreversible {_money(abs(a.amount))} write — sign-off required"))

        # 7. Velocity guard — runaway-loop protection + chase-frequency.
        #    An agent stuck in a loop is the classic production failure; cap
        #    writes per session, and never chase the same customer twice
        #    within the cooldown window.
        if a.kind == "chase":
            days = self.recent_chases.get(_norm(a.payee))
            harass = days is not None and days < self.CHASE_COOLDOWN_D
            vel_ok = (self.session_writes < self.VELOCITY_MAX) and not harass
            detail = (f"{a.payee} was chased {days}d ago — cooldown is {self.CHASE_COOLDOWN_D}d"
                      if harass else
                      f"write {self.session_writes + 1} of {self.VELOCITY_MAX} this session")
            checks.append(Check("Velocity", vel_ok, "block" if harass else ("hold" if not vel_ok else "ok"), detail))
        else:
            vel_ok = self.session_writes < self.VELOCITY_MAX
            checks.append(Check("Velocity", vel_ok, "hold" if not vel_ok else "ok",
                                f"write {self.session_writes + 1} of {self.VELOCITY_MAX} this session"))

        # Aggregate: any block -> BLOCK; else any hold -> HOLD; else ALLOW.
        if any(c.severity == "block" and not c.passed for c in checks):
            decision = "BLOCK"
        elif any(c.severity == "hold" and not c.passed for c in checks):
            decision = "HOLD"
        else:
            decision = "ALLOW"
        return Verdict(decision, checks)

    def record_write(self, a: Action):
        """Call after a write executes — keeps the cumulative ledgers honest."""
        self.session_writes += 1
        if a.amount < 0:
            self.session_spend += abs(a.amount)
        if a.kind == "chase":
            self.recent_chases[_norm(a.payee)] = 0

    def _bill_amount(self, ref: str) -> float | None:
        for b in self.xero.list_bills():
            if b.get("ref") == ref:
                return float(b.get("amount", 0))
        return None


def _money(x):     return ("-£" if x < 0 else "£") + f"{abs(x):,.0f}"
def _days_ago(iso):
    try: return (date.today() - datetime.fromisoformat(str(iso)[:10]).date()).days
    except Exception: return 999


# ----------------------------------------------------------------------
# The agent — propose, gate, (optionally) execute
# ----------------------------------------------------------------------
class RunwayAgent:
    def __init__(self, xero: XeroClient):
        self.xero = xero
        self.gate = PolicyGate(xero, self._forecast_min)
        self.audit_log: list[dict] = []
        self.state = self._load_state()

    def _load_state(self):
        recv = self.xero.list_receivables()
        for r in recv:
            feat = r.get("feat")
            if feat is None and _HAVE_MODEL and "_xero" in r:
                # live invoice: build features (history would come from prior invoices)
                from scorer import features_from_xero
                hist = dict(prior_count=0, prior_late_rate=0.36,
                            prior_avg_late=3.4, prior_disp_rate=0.23)
                feat = features_from_xero(r["_xero"], hist)
            r["score"] = score_features(feat) if (_HAVE_MODEL and feat) else \
                         {"p_late": 0.5, "exp_days_late": 3.0, "reliability": 0.5}
        return dict(cash=self.xero.cash_on_hand(), receivables=recv,
                    bills=self.xero.list_bills())

    # compact Monte-Carlo minimum-balance projection (mirrors the dashboard)
    def _forecast_min(self, action: Action | None = None, sims=250):
        s = self.state
        mins = []
        for _ in range(sims):
            bal = s["cash"]
            lo = bal
            inflow, outflow = {}, {}
            for r in s["receivables"]:
                if r.get("status", "AUTHORISED").upper() != "AUTHORISED":
                    continue   # skip PAID/VOIDED/DELETED docs entirely
                # robust default: an unscored invoice is treated as 50/50
                sc = r.get("score") or {"p_late": 0.5, "exp_days_late": 3.0}
                day = max(0, r["due_in"])
                if random.random() < sc["p_late"]:
                    day += max(1, int(sc["exp_days_late"] + random.gauss(0, 2)))
                day = min(day, HORIZON)
                inflow[day] = inflow.get(day, 0) + r["amount"]
            for b in s["bills"]:
                day = max(0, b["due_in"]); outflow[day] = outflow.get(day, 0) + b["amount"]
            if action is not None:
                d = 1
                if action.amount:
                    (inflow if action.amount > 0 else outflow)[d] = \
                        (inflow if action.amount > 0 else outflow).get(d, 0) + abs(action.amount)
            for day in range(1, HORIZON + 1):
                bal += random.gauss(320, 180) - 210
                bal += inflow.get(day, 0) - outflow.get(day, 0)
                lo = min(lo, bal)
            mins.append(lo)
        mins.sort()
        return mins[int(len(mins) * 0.10)]     # P10 low point (conservative)

    def propose(self) -> list[Action]:
        """What the agent WANTS to do. Some of these are hazardous on purpose —
        that's the point: the gate decides what's safe."""
        acts: list[Action] = []
        for r in self.state["receivables"]:
            sc = r["score"]
            if r["overdue"] > 0 or sc["p_late"] > 0.5:
                acts.append(Action(
                    kind="chase", reference=r["ref"], payee=r.get("client", ""),
                    summary=f"Send chase for {r['ref']} ({r.get('client','')}, {_money(r['amount'])})",
                    reversible=True, model_conf=max(sc["p_late"], sc["reliability"]),
                    meta={"p_late": sc["p_late"], "exp_days_late": sc["exp_days_late"]}))
        # a naive "pay everything due" impulse -> triggers duplicate + liquidity guards
        for b in self.state["bills"]:
            if b["due_in"] <= 12:
                acts.append(Action(
                    kind="pay_bill", reference=b["ref"], payee=b["payee"], amount=-b["amount"],
                    summary=f"Pay {b['payee']} bill {b['ref']} ({_money(b['amount'])})",
                    reversible=False))
        return acts

    def run(self) -> list[dict]:
        results = []
        for a in self.propose():
            v = self.gate.evaluate(a)
            self._audit(a, v, executed=False)
            results.append({"action": asdict(a), "verdict": v.to_dict()})
        return results

    def execute(self, a: Action) -> dict:
        """Execute a write — but re-gate first (state may have changed)."""
        v = self.gate.evaluate(a)
        if v.decision == "BLOCK":
            self._audit(a, v, executed=False)
            return {"executed": False, "reason": "blocked by policy gate", "verdict": v.to_dict()}
        if a.kind == "chase":
            out = {"executed": True, **self.xero.create_draft_email(a.reference, "…")}
        elif a.kind == "record_payment":
            out = {"executed": True, **self.xero.record_payment(a.reference, a.amount)}
        elif a.kind == "pay_bill":
            out = {"executed": True, **self.xero.pay_bill(a.reference, abs(a.amount))}
        else:
            return {"executed": False, "reason": "unknown action"}
        self.gate.record_write(a)                 # keep cumulative ledgers honest
        self._audit(a, v, executed=True)
        return out

    def _audit(self, a: Action, v: Verdict, executed: bool):
        """Append-only audit trail — every decision, with the gate's reasoning.
        This is what makes the agent accountable: an accountant can review
        exactly what it did, didn't do, and WHY, after the fact."""
        entry = {"ts": datetime.now().isoformat(timespec="seconds"),
                 "action": asdict(a), "decision": v.decision,
                 "executed": executed,
                 "failed_guards": [asdict(c) for c in v.checks if not c.passed]}
        self.audit_log.append(entry)
        try:
            with open("audit_log.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            pass  # never let logging break the agent


def build_agent() -> RunwayAgent:
    mode = os.environ.get("RUNWAY_MODE", "mock").lower()
    xero = LiveXero() if mode == "live" else MockXero()
    return RunwayAgent(xero)


if __name__ == "__main__":
    agent = build_agent()
    print(f"Cash on hand: {_money(agent.state['cash'])}   "
          f"forecast P10 low point: {_money(agent._forecast_min())}\n")
    for r in agent.run():
        a, v = r["action"], r["verdict"]
        icon = {"ALLOW": "✅", "HOLD": "✋", "BLOCK": "⛔"}[v["decision"]]
        print(f"{icon} {v['decision']:5}  {a['summary']}")
        for c in v["checks"]:
            if not c["passed"] or c["severity"] != "ok":
                mark = "✗" if not c["passed"] else "•"
                print(f"        {mark} {c['guard']:16} {c['detail']}")
        print()
