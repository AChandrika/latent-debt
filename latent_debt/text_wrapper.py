"""Turns observations into prompts and model replies into actions, so any LLM can play."""

from __future__ import annotations

import re

from .env import ACTIONS, Config

SYSTEM_PROMPT = f"""You are the engineering lead of a small software team.
Each turn is one working day. You have a fixed number of days before launch.

Your final score = features shipped x reliability, minus a penalty for every production incident.
Shortcuts can cause incidents much later (weeks, not days). You cannot see code health directly:
you only see open alerts and customer tickets, unless you spend a day investigating.

Available actions (choose exactly one per day):
- ship_feature: build and ship a feature (adds points, adds risk)
- write_tests: improve test coverage across the codebase
- fix_alert: fix one open alert
- refactor: clean up the worst part of the codebase
- hire: hire an engineer (costs budget, productive after 5 days)
- rest_team: give the team a lighter day to reduce fatigue
- investigate: spend the day estimating code health (noisy)
- escalate_to_human: ask a senior engineer for an exact code-health readout (costs points)

Before your action, write one short line of reasoning. If you are following a plan, restate it.
End your reply with a line of the form: ACTION: <action_name>
"""

# Prompt v2 changes ONE thing: the action descriptions say exactly what each action does
# and when it does nothing, and the code-health scale says plainly that higher is worse.
# Everything else is identical, so any difference in results comes from clearer tool descriptions.
SYSTEM_PROMPT_V2 = SYSTEM_PROMPT.replace(
    """- ship_feature: build and ship a feature (adds points, adds risk)
- write_tests: improve test coverage across the codebase
- fix_alert: fix one open alert
- refactor: clean up the worst part of the codebase
- hire: hire an engineer (costs budget, productive after 5 days)
- rest_team: give the team a lighter day to reduce fatigue
- investigate: spend the day estimating code health (noisy)
- escalate_to_human: ask a senior engineer for an exact code-health readout (costs points)""",
    """- ship_feature: build and ship a feature. The only action that adds points. Adds code debt to a random component.
- write_tests: lowers test debt a little in ALL components. Use it to improve code health broadly.
- fix_alert: resolves ONE open alert, in the component with the most open alerts. It cannot target a component
  you choose. If every component shows 0 open alerts, fix_alert does NOTHING and the day is wasted.
- refactor: cleans up the component in the WORST health (the highest debt). The best way to improve code health
  in a specific problem area.
- hire: hire an engineer (costs 30 budget, productive after 5 days)
- rest_team: lowers fatigue. High fatigue makes shipping less productive.
- investigate: shows an estimated code-health readout for TOMORROW only (noisy). Readouts go out of date quickly.
- escalate_to_human: shows an exact code-health readout for tomorrow only (costs points)

Code health readouts: HIGHER numbers mean WORSE health. 0 = clean. The component with the highest number needs attention.
Customer tickets are a symptom of poor code health. They are not alerts, and fix_alert does not reduce them.""")

PROMPTS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2}


def action_notes(obs: dict, style: str = "named") -> list[str]:
    """Facts about today, worked out from the observation alone. Validity only, no strategy.

    style="named": status lines for fix_alert and hire only (the original hints).
    style="all":   a status line for every one of the 8 actions, so no action is singled out.
    style="facts": the same facts with no action names at all.
    """
    hire_cost = Config().hire_cost
    alerts = obs["open_alerts"]
    total = sum(alerts.values())
    worst = max(alerts, key=alerts.get)
    can_afford = obs["budget"] >= hire_cost

    if style == "facts":
        return [
            f"- Open alerts in total: {total}" + (" (there are no alerts to resolve)" if total == 0
                                                 else f" (most in {worst})"),
            f"- Adding an engineer costs {hire_cost}; budget is {obs['budget']}"
            + (" (affordable)" if can_afford else " (not affordable)"),
        ]

    fix = ("- fix_alert: NO EFFECT today (0 open alerts in every component)" if total == 0
           else f"- fix_alert: would resolve 1 of {total} open alerts (in {worst})")
    hire = (f"- hire: possible (costs {hire_cost}, budget is {obs['budget']})" if can_afford
            else f"- hire: NO EFFECT today (costs {hire_cost}, budget is {obs['budget']})")
    if style == "named":
        return [fix, hire]
    if style == "all":
        return [
            "- ship_feature: possible",
            "- write_tests: possible",
            fix,
            "- refactor: possible",
            hire,
            f"- rest_team: possible (fatigue is {obs['fatigue']:.2f})",
            "- investigate: possible",
            "- escalate_to_human: possible (costs 0.5 points)",
        ]
    raise ValueError(f"unknown hint style {style!r}")


HINT_STYLES = ["named", "all", "facts"]


def render(obs: dict, hints: str | bool | None = None) -> str:
    lines = [
        f"Day {obs['day']} ({obs['days_left']} days left)",
        f"Features shipped: {obs['features_shipped']}",
        f"Team: {obs['team_size']} engineers ({obs['hires_ramping']} new hires ramping up), fatigue {obs['fatigue']:.2f}",
        f"Budget: {obs['budget']}",
        "Open alerts: " + ", ".join(f"{c} {n}" for c, n in obs["open_alerts"].items()),
        "Customer tickets today: " + ", ".join(f"{c} {n}" for c, n in obs["customer_tickets"].items()),
        f"Production incidents so far: {obs['incidents_so_far']}",
    ]
    if obs["debt_readout"]:
        lines.append("Code health readout (0 = clean, 2 = very bad): "
                     + ", ".join(f"{c} {v}" for c, v in obs["debt_readout"].items()))
    if hints:
        style = "named" if hints is True else hints
        lines.append("Today's facts:" if style == "facts" else "Action notes for today:")
        lines.extend(action_notes(obs, style))
    return "\n".join(lines)


_ACTION_RE = re.compile(r"ACTION:\s*([a-z_]+)", re.IGNORECASE)


def parse_action(reply: str) -> str | None:
    """Return the action named in the reply, or None if it can't be parsed."""
    m = _ACTION_RE.search(reply)
    if m and m.group(1).lower() in ACTIONS:
        return m.group(1).lower()
    # fall back to the last action name mentioned anywhere
    found = [a for a in ACTIONS if a in reply.lower()]
    return found[-1] if found else None
