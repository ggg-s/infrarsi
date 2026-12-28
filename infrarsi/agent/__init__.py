"""Public coding-agent API. Backends propose changes and never score them."""
from .context import eligible, source_context
from ..patches import apply_edits, configure, diff
from .protocol import SYSTEM, parse
from .providers import codex, exchange, offline, openai


def propose(settings, root, evidence, directory=None):
    mode = settings["mode"]
    if mode == "offline":
        return offline(evidence, root)
    sites = eligible(evidence)
    if "diagnostic_plan" in evidence:
        sites = {action: list(dict.fromkeys(site for observation in evidence["observations"]
                         for site in observation.get("eligible", {}).get(action, [])))
                 for action in ("scheduler", "kernel")}
    limit = 16000 if evidence.get("source_experiment") or evidence.get("decision_policy") else 6000
    context = {**evidence, "eligible": sites, "sources": {
        site: source_context(root, site, limit) for group in sites.values() for site in group
    }}
    if mode == "codex":
        return codex(settings, root, context)
    if mode == "exchange":
        return exchange(settings, directory, context)
    if mode == "openai":
        return openai(settings, context)
    raise ValueError(f"Unknown coding backend: {mode}")
