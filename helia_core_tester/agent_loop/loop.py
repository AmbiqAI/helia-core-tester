"""Campaign loop: budget, ledger rows and submit."""

from __future__ import annotations

import json
import subprocess
import time

from helia_core_tester.hardware.candidate_eval import VERDICT_EXITS

from . import judge
from .config import Campaign
from .ledger import EXIT_BUDGET, Ledger, agent_view, ledger_row, next_note, passing_evals
from .legs import LockBusy, file_lock
from .workspace import Workspace


def _emit(ws: Workspace, eid: str, view: dict) -> int:
    text = json.dumps(view, indent=1)
    ws.results.mkdir(parents=True, exist_ok=True)
    (ws.results / f"{eid}.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return view["exit_code"]


def submit(ws: Workspace, runner=subprocess.run, checker=judge.run_check) -> int:
    """Freeze, check, run every leg, record."""
    campaign, facts = ws.load()
    deadline = time.monotonic() + campaign.submit_deadline_s
    ledger = Ledger(ws.ledger)
    try:
        return _submit_locked(ws, campaign, facts, ledger, deadline, runner, checker)
    except LockBusy:
        # Another submit holds the lock.
        ledger.append({"eval": None, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "verdict": "error",
                       "charged": False, "infra": True, "note": "submit lock busy"})
        print(json.dumps({"verdict": "error", "exit_code": VERDICT_EXITS["error"],
                          "evals_left": campaign.evals - ledger.charged(),
                          "note": "Another submit is running; not charged."}))
        return VERDICT_EXITS["error"]


def _submit_locked(ws: Workspace, campaign: Campaign, facts: dict, ledger: Ledger, deadline: float, runner,
                   checker) -> int:
    with file_lock(ws.root / ".submit.lock", deadline - judge.MIN_EVAL_S):
        if ledger.charged() >= campaign.evals:
            print(json.dumps({"verdict": "budget_spent", "exit_code": EXIT_BUDGET, "evals_left": 0}))
            return EXIT_BUDGET
        if ledger.infra_streak() >= campaign.max_infra_errors:
            print(json.dumps({"verdict": "error", "exit_code": VERDICT_EXITS["error"],
                              "note": "The board keeps failing. Stop and write your summary."}))
            return VERDICT_EXITS["error"]
        if facts.get("toolchains") and judge.toolchain_drift(campaign, facts):
            ledger.append({"eval": None, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "verdict": "error",
                           "charged": False, "infra": True, "note": "toolchain changed"})
            print(json.dumps({"verdict": "error", "exit_code": VERDICT_EXITS["error"],
                              "note": "Compiler changed since init; not charged. Stop."}))
            return VERDICT_EXITS["error"]
        eid = ledger.next_id()
        judged = judge.judge_tree(ws, campaign, facts, ws.agent, ws.submit_dir, eid, ws.ledger, deadline, runner,
                                  checker)
        if not judged.ok:
            ledger.append(ledger_row(eid, judged.overall, judged.legs, charged=False, infra=False, size=judged.size,
                                     diff=judged.diff, attempts=judged.attempts, runs=campaign.runs))
            view = {"verdict": "rejected", "exit_code": VERDICT_EXITS["rejected"],
                    "evals_left": campaign.evals - ledger.charged(),
                    "note": "Failed check before the board; not charged.", **judged.checked}
            return _emit(ws, eid, view)
        ledger.append(ledger_row(eid, judged.overall, judged.legs, charged=not judged.infra, infra=judged.infra,
                                 size=judged.size, diff=judged.diff, attempts=judged.attempts, runs=campaign.runs))
        legs = judged.legs
        note = None
        if judged.infra:
            # No free scores from earlier legs.
            legs = {}
            note = "Board busy or failing; not charged. Submit again."
        elif judged.overall == "error":
            note = "The board run failed; check for faults or hangs."
        left = campaign.evals - ledger.charged()
        next_step = None if judged.infra else next_note(passing_evals(ledger.rows(), campaign.runs), left,
                                                        campaign.size_budget, judged.overall == "pass")
        view = agent_view(judged.overall, legs, evals_left=left, size=judged.size,
                          runs=campaign.runs, note=note, next_step=next_step)
        return _emit(ws, eid, view)
