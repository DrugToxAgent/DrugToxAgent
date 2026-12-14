"""Heuristic natural language parsing for DrugToxAgent input."""

import re
from typing import Any


def heuristic_nl_parse(
    text: str,
    endpoint_aliases: dict[str, str],
    validate_endpoints_fn,
    cjk_re: re.Pattern,
) -> dict[str, Any]:
    """Rule-based fallback: extract drug names and endpoints from NL text."""
    endpoints: list[str] = []
    drug_name = ""

    # ── Extract endpoints from keyword matching ───────────────────────
    text_lower = text.lower()
    seen: set[str] = set()
    for alias, ep in endpoint_aliases.items():
        if cjk_re.search(alias):
            pattern = re.escape(alias)
        else:
            pattern = r'\b' + re.escape(alias) + r'\b'
        if re.search(pattern, text_lower) and ep not in seen:
            seen.add(ep)
            endpoints.append(ep)

    # ── Extract drug name: strip common NL patterns ───────────────────
    cleaned = text
    # Remove question words and endpoint keywords
    for pattern in [
        r"(?i)(what|how|is|are|does|do|can|would|could|will|please|分析|评估|调查|查询|请问|有没有|是否)",
        r"(?i)(toxicity|toxic|毒[性作用]|风险|安全|危害|endpoint|预测|评估)",
        r"(?i)(dili|herg|ames|mutagenicity|carcinogenicity|nephrotoxicity|neurotoxicity|cardiotoxicity)",
        r"(?i)(肝[脏毒]|心脏|肾[脏毒]|神经|致癌|突变|药物性)",
        r"[？?。，,、！!的了吗呢吧啊呢与和及对对于关于]",
    ]:
        cleaned = re.sub(pattern, " ", cleaned)
    # Collapse whitespace and pick the longest meaningful token
    tokens = [t.strip() for t in cleaned.split() if t.strip() and len(t.strip()) > 1]
    if tokens:
        drug_name = max(tokens, key=len)

    return {
        "drug_name": drug_name,
        "smiles": "",
        "endpoints": endpoints,
    }
