"""
TRACK 7 — VLM inspection report (prompting, NOT fine-tuning).

Takes structured findings from the pipeline and produces a pilot-readable
markdown report via the Anthropic API. Set ANTHROPIC_API_KEY in your env.
Falls back to a deterministic template if no key (so demos never break).
"""
from __future__ import annotations

import json
import os

SYSTEM = """You are an aircraft pre-flight inspection assistant generating a \
walkaround report for a Cessna 172 from machine-vision findings.
Rules:
- Be factual. Only state what is in the findings JSON. Never invent observations.
- Order: 1) GO / NO-GO style summary 2) Critical failures 3) Items not inspected \
(pilot must check manually) 4) Passed checks (brief) 5) Coverage notes.
- Severity language: 'FAIL' on critical items = clearly tell the pilot NOT to fly \
until resolved. NOT_INSPECTED = instruct manual verification.
- End with: 'This automated report does not replace the pilot-in-command's \
responsibility to perform the pre-flight inspection per the POH.'
- Markdown, concise, no fluff."""


def _template_fallback(findings: dict) -> str:
    """Deterministic report when no API key — same structure, no LLM."""
    chk = findings["checklist"]
    fails = [c for c in chk if c["status"] == "FAIL"]
    skipped = [c for c in chk if c["status"] == "NOT_INSPECTED"]
    passed = [c for c in chk if c["status"] == "PASS"]
    lines = ["# Walkaround Inspection Report (automated)", ""]
    lines.append(f"**Result: {'ATTENTION REQUIRED' if fails or skipped else 'ALL CHECKS PASSED'}**")
    lines.append(f"Zone coverage: {findings['coverage']['coverage_pct']}% "
                 f"(missed: {', '.join(findings['coverage']['zones_missed']) or 'none'})")
    if fails:
        lines += ["", "## ❌ Failures — resolve before flight"]
        lines += [f"- **{c['id']}** ({c['zone']}): {c['text']} — {c['detail']}" for c in fails]
    if skipped:
        lines += ["", "## ⚠️ Not inspected — verify manually"]
        lines += [f"- **{c['id']}** ({c['zone']}): {c['text']}" for c in skipped]
    if passed:
        lines += ["", "## ✅ Passed", *[f"- {c['id']}: {c['text']}" for c in passed]]
    lines += ["", "---", "*This automated report does not replace the "
              "pilot-in-command's responsibility to perform the pre-flight "
              "inspection per the POH.*"]
    return "\n".join(lines)


def generate(findings: dict, model: str = "claude-sonnet-4-20250514") -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[report] ANTHROPIC_API_KEY not set -> template fallback")
        return _template_fallback(findings)
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=model,
            max_tokens=2000,
            system=SYSTEM,
            messages=[{"role": "user", "content":
                       "Findings JSON:\n```json\n"
                       + json.dumps(findings, indent=2) + "\n```\n"
                       "Generate the inspection report."}],
        )
        return msg.content[0].text
    except Exception as exc:  # never let report generation kill the pipeline
        print(f"[report] API failed ({exc}) -> template fallback")
        return _template_fallback(findings)
