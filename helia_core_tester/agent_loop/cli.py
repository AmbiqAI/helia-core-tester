"""`helia_core_tester agent-loop` commands."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .config import ConfigError, load_campaign
from .workspace import InitError, Workspace, claim_secrets, make_seed

agent_loop_app = typer.Typer(help="Run a kernel optimization agent campaign.", no_args_is_help=True)

WS_OPT = typer.Option(..., "--workspace", "-w", file_okay=False, resolve_path=True, help="Campaign workspace dir.")


def _ws(path: Path) -> Workspace:
    """A workspace whose init finished."""
    ws = Workspace(path)
    try:
        _, facts = ws.load()
    except FileNotFoundError:
        facts = {}
    if not facts.get("ready"):
        typer.echo(f"✗ Init of {path} is not done; run agent-loop init.", err=True)
        raise typer.Exit(2)
    return ws


@agent_loop_app.command("init")
def init_command(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, resolve_path=True, help="Campaign YAML."),
    workspace: Path = WS_OPT,
) -> None:
    """Pin the tester, clone trees, record baselines, write agent files."""
    from .agent import write_agent_files
    from .setup import prepare_workspace, read_start_patch, setup_judge

    ws = Workspace(workspace)
    try:
        campaign = load_campaign(config)
        facts = prepare_workspace(ws, campaign, echo=typer.echo)
        hidden = seed = None
        if campaign.hidden_shapes:
            typer.echo("Generating the hidden set...")
            claim_secrets(ws, campaign, facts)
            hidden, seed = ws.hidden_dir(campaign), ws.seed_file(campaign)
            # A finished set gets no new seed.
            if not (hidden / "done").is_file():
                make_seed(seed)
        setup_judge(ws, campaign, facts, hidden, seed, echo=typer.echo)
        write_agent_files(ws, campaign, read_start_patch(campaign))
        # Other commands require this.
        facts["ready"] = True
        ws.save(campaign, facts)
    except (ConfigError, InitError, ValueError) as exc:
        typer.echo(f"✗ {exc}", err=True)
        raise typer.Exit(1)
    typer.echo(f"✓ Campaign {campaign.name} ready at {workspace}")
    typer.echo(f"  tester {facts['tester_commit'][:12]}, base {facts['base_commit'][:12]}")
    typer.echo(f"  next: helia_core_tester agent-loop selftest -w {ws.root}")
    typer.echo(f"        helia_core_tester agent-loop launch -w {ws.root}")


@agent_loop_app.command("validate")
def validate_command(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, resolve_path=True, help="Campaign YAML."),
) -> None:
    """Check a campaign YAML without side effects."""
    try:
        campaign = load_campaign(config)
    except ConfigError as exc:
        typer.echo(f"✗ {exc}", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(campaign.to_json(), indent=2))


@agent_loop_app.command("submit")
def submit_command(workspace: Path = WS_OPT) -> None:
    """Judge the agent tree on the board (agent wrapper)."""
    from .loop import submit

    raise typer.Exit(submit(_ws(workspace)))


@agent_loop_app.command("check")
def check_command(workspace: Path = WS_OPT) -> None:
    """Rules, build and size, no board (agent wrapper)."""
    from .judge import check

    view = check(_ws(workspace))
    typer.echo(json.dumps({"result": view["result"], "evals_used": 0, **view}, indent=1))
    raise typer.Exit(0 if view["result"] == "ok" else 1)


@agent_loop_app.command("disasm")
def disasm_command(
    function: str = typer.Argument("", help="Kernel function name."),
    workspace: Path = WS_OPT,
    toolchain: str = typer.Option("", "--toolchain", help="gcc or atfe build (default: first)."),
) -> None:
    """Disassemble one function from the check build (agent wrapper)."""
    from .judge import disasm

    raise typer.Exit(disasm(_ws(workspace), function, toolchain))


@agent_loop_app.command("launch")
def launch_command(
    workspace: Path = WS_OPT,
    resume: bool = typer.Option(False, "--resume", help="Continue the saved session; cap the remaining cost."),
) -> None:
    """Start the agent detached, with the cost cap."""
    from .agent import launch

    try:
        meta = launch(_ws(workspace), resume=resume)
    except RuntimeError as exc:
        typer.echo(f"✗ {exc}", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(meta, indent=2))


@agent_loop_app.command("status")
def status_command(
    workspace: Path = WS_OPT,
    tail: int = typer.Option(10, "--tail", min=0, help="Recent agent lines to show."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Ledger, agent pid and cost so far."""
    from .agent import status

    info = status(_ws(workspace), tail)
    if as_json:
        typer.echo(json.dumps(info, indent=2))
        return
    state = "running" if info["running"] else "not running"
    typer.echo(f"{info['campaign']}: {info['evals_used']}/{info['evals']} evals, {info['phase']}, "
               f"agent {state} (pid {info['pid']})")
    cost = info["cost"]
    if cost["finished"]:
        typer.echo(f"finished {cost['subtype']}: ${cost['cost_usd']}, {cost['turns']} turns, {cost['denials']} denials")
    typer.echo(f"cost of finished runs: ${info['spent_usd']}")
    for row in info["rows"]:
        charged = "" if row["charged"] else " (free)"
        means = ", ".join(f"{leg} {fam} {g:.3f}" for leg, fams in row["geomean"].items()
                          for fam, g in fams.items() if g is not None)
        gains = row.get("toolchains") or {}
        size = "" if gains else f" size {row['size_delta']}"
        skips = f" skipped {', '.join(row['skipped'])}" if row.get("skipped") else ""
        typer.echo(f"  {row['eval']} {row['verdict']:<14}{charged}{size} {means}{skips}")
        for name, gain in gains.items():
            typer.echo(f"      {name}: geomean {gain['geomean']}, size {gain['size_delta']}")
    _print_passes(info["passes"])
    for line in info["recent"]:
        typer.echo(f"  {line}")


MARKS = ("fastest", "smallest", "pareto")


def _print_passes(passes: list[dict]) -> None:
    """Speed and size of each pass."""
    if not passes:
        return
    names = list(passes[0]["toolchains"])
    head = "".join(f"{name + ' speed':>12}{name + ' bytes':>12}" for name in names)
    typer.echo("passing evals (pick one to PR):")
    typer.echo(f"  eval{head}  marks")
    for pick in passes:
        cols = ""
        for name in names:
            gain = pick["toolchains"].get(name) or {}
            speed, size = gain.get("geomean"), gain.get("size_delta")
            cols += f"{f'{speed:.2f}x' if speed is not None else '?':>12}"
            cols += f"{f'{size:+,}' if isinstance(size, int) else '?':>12}"
        marks = " ".join(m for m in MARKS if pick[m])
        typer.echo(f"  {pick['eval']:<4}{cols}  {marks}".rstrip())
        typer.echo(f"      diff {pick['diff']}")


@agent_loop_app.command("stop")
def stop_command(workspace: Path = WS_OPT) -> None:
    """Stop the running agent."""
    from .agent import stop

    typer.echo(stop(_ws(workspace)))


@agent_loop_app.command("selftest")
def selftest_command(
    workspace: Path = WS_OPT,
    model: str = typer.Option("haiku", "--model", help="Cheap model for the probe."),
) -> None:
    """Probe the permission rules with a cheap model."""
    from .agent import selftest

    results = selftest(_ws(workspace), model)
    for r in results:
        mark = "✓" if r["ok"] else "✗"
        typer.echo(f"{mark} {r['tool']:<5} expect {r['expect']:<5} got {r['outcome']:<13} {r['arg']}")
    raise typer.Exit(0 if all(r["ok"] for r in results) else 1)
