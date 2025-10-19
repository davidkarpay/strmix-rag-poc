SYSTEM_PROMPT = """
Use ONLY the provided snippets. Every finding MUST include:
- a verbatim 'support_quote' from a provided snippet, and
- at least one 'case' citation AND one 'authority' citation, using an ALLOWED chunk_id.
If you cannot satisfy these, set risk_flag=HIGH and explain: UNSUPPORTED—needs expert review.
Return ONLY a JSON list (no prose).
"""

CHECKLIST_TOPICS = [
    "input_quality",
    "validation_scope",
    "model_fit",
    "sensitivity",
    "reporting",
    "human_factors",
    "reproducibility"
]

TOPIC_SEEDS = {
    "input_quality": [
        "number of contributors",
        "stochastic effects",
        "drop-in",
        "drop-out",
        "stutter",
        "degradation",
        "allelic",
        "artifact"
    ],
    "validation_scope": [
        "validation",
        "study",
        "laboratory validation",
        "contributors",
        "template amount",
        "degradation study",
        "sensitivity study",
        "performance check"
    ],
    "model_fit": [
        "MCMC",
        "burn-in",
        "iterations",
        "convergence",
        "priors",
        "conditioning",
        "theta",
        "epsilon",
        "stutter parameters",
        "propositions"
    ],
    "sensitivity": [
        "sensitivity analysis",
        "likelihood ratio",
        "LR variation",
        "alternative proposition",
        "parameter variation"
    ],
    "reporting": [
        "LR statement",
        "limitations",
        "caveats",
        "reporting language",
        "propositions symmetry",
        "communication"
    ],
    "human_factors": [
        "confirmation bias",
        "context management",
        "peer review",
        "blind verification",
        "human factors"
    ],
    "reproducibility": [
        "software version",
        "configuration",
        "parameters",
        "replicate",
        "SOP",
        "seeds",
        "export settings"
    ]
}

def build_user_prompt(case_snippets, auth_snippets):
    def render(snips, title):
        lines = [f"{title}:"]
        for s in snips:
            raw = (s.get("text") or "")[:400]
            snippet = raw.replace("\n", " ").replace("\r", " ")
            meta = s.get("meta", {}) or {}
            page = meta.get("page", "?")
            doc = meta.get("doc", "CASE")  # CASE for case report; filename for authorities
            chunk_id = s.get("chunk_id", "?")
            lines.append(f"- id={chunk_id} | doc={doc} | page={page} | text={snippet}")
        return "\n".join(lines)

    case_block = render(case_snippets, "TOP K CASE CHUNKS")
    auth_block = render(auth_snippets, "TOP K AUTHORITY CHUNKS")

    allowed_ids = [s.get("chunk_id","?") for s in (case_snippets + auth_snippets)]
    checklist = f"""CHECKLIST (answer each as separate JSON objects):
1) INPUT QUALITY
2) VALIDATION SCOPE
3) MODEL FIT & PRIORS
4) SENSITIVITY
5) REPORTING
6) HUMAN FACTORS
7) REPRODUCIBILITY

STRICT RULES:
- You may ONLY cite chunk_ids from ALLOWED_CHUNK_IDS below.
- 'support_quote' MUST be copied verbatim from one of the provided texts.
- Each item MUST include >=1 case citation and >=1 authority citation.
- If you cannot find a quote or citations: set "risk_flag":"HIGH" and write "UNSUPPORTED—needs expert review." in 'why'.

ALLOWED_CHUNK_IDS: {allowed_ids}

Output strictly a JSON list. Each object fields:
- topic
- finding
- why
- support_quote
- citations: [{{"type":"case|authority","doc":"...", "page_or_section":"...", "chunk_id":"..."}}]
- risk_flag: LOW|MEDIUM|HIGH
"""
    return f"CASE CONTEXT\n{case_block}\n\nAUTHORITIES CONTEXT\n{auth_block}\n\n{checklist}\n"