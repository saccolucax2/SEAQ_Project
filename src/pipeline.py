import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from graph_context import APP_CONFIGS, DATA_CTX_DIR, get_driver, get_enriched_graph_context
from local_rag import LocalRAG, PKG_DIR
from slm_client import slm_call

REQ_DIR = PKG_DIR / "data_injection" / "requests"
APP_REQUESTS = {
    "ecommerce": "requests_ecommerce.jsonl",
    "employee": "requests_employee.jsonl",
    "logistics": "requests_logistics.jsonl",
    "healthcare": "requests_healthcare.jsonl",
    "social_media": "requests_social_media.jsonl",
    "education": "requests_education.jsonl",
}

TAXONOMY_FLAT = [
    "rbac", "abac", "rebac", "risk_based_authz", "allow_deny",
    "jwt_auth", "token_auth", "image_auth", "user_auth",
    "resource_validation", "resource_config_validation", "k8s_validation",
    "hpa_validation", "job_validation", "version_validation", "pattern_validation",
    "dependency_validation", "container_image_tag_validation", "typosquatting_check",
    "cve_check", "ci_cd_validation", "iac_validation",
    "aws_iam_policy", "aws_s3_validation", "resource_tagging", "aws_plan_check",
    "access_logging",
]

ERROR_PATTERNS = {
    "missing_if": r"`if` keyword is required before rule body",
    "missing_contains": r"`contains` keyword is required for partial set rules",
    "unexpected_if": r"unexpected if keyword",
    "undefined_variable": r"undefined variable",
    "rego_parse_error": r"rego_parse_error",
    "rego_type_error": r"rego_type_error",
    "rego_unsafe_var_error": r"rego_unsafe_var_error",
    "rego_compile_error": r"rego_compile_error",
}


def classify_request(user_request: str, model: str) -> tuple[dict, dict]:
    options = ", ".join(TAXONOMY_FLAT)
    prompt = f"""You are a policy assistant that classifies natural language access policy requests into structured JSON fields.
Always return ONLY a valid JSON object using this format:
{{
  "actors": [...],
  "targets": [...],
  "action": "...",
  "policy_type": "..." // One of: {options}
}}

Example 1:
Request: "Only allow customers to place orders by POSTing to /order"
{{"actors": ["customer"], "targets": ["Order Service"], "action": "POST", "policy_type": "rbac"}}

Example 2:
Request: "Write access control policies for identity-api and basket-service"
{{"actors": [], "targets": ["identity-api", "basket-service"], "action": "access", "policy_type": "rbac"}}

Now classify this request:
User request: "{user_request}"
"""
    stats, raw = slm_call(prompt, model=model, json_mode=True)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {}

    actors = parsed.get("actors", [])
    targets = parsed.get("targets", [])
    normalized = {
        "actors": actors if isinstance(actors, list) else [actors],
        "targets": targets if isinstance(targets, list) else [targets],
        "action": str(parsed.get("action", "access")),
        "policy_type": str(parsed.get("policy_type", "rbac")),
    }
    return stats, normalized


def build_generation_prompt(
    user_request: str,
    actors: list[str],
    action: str,
    targets: list[str],
    policy_type: str,
    graph_context: str,
    example: dict,
    opa_docs: list[dict],
    data_context_path: Path,
) -> str:
    with open(data_context_path, "r", encoding="utf-8") as f:
        data_ctx = json.load(f)
    with open(PKG_DIR / "input_schema.json", "r", encoding="utf-8") as f:
        input_schema = json.load(f)
    with open(PKG_DIR / "policy_schema.json", "r", encoding="utf-8") as f:
        policy_schema = json.load(f)

    docs_section = "\n\n---\n\n".join(
        f"## {c['title']}\n\n{c['embedding_text']}" for c in opa_docs
    )

    return f"""You are a policy generation assistant for Open Policy Agent (OPA). Based on the user request and context, generate a **single valid Rego policy** using the latest OPA syntax (>= v0.58.0).

## Parsed Input
- **User Request**: "{user_request}"
- **Actors**: {', '.join(actors) if actors else 'unspecified'}
- **Action**: {action}
- **Targets**: {', '.join(targets) if targets else 'unspecified'}
- **Policy Type**: {policy_type}

You are given the following access control configuration:
```json
{json.dumps(data_ctx["permissions"], indent=2)}
```

You are given the following input schema:
```json
{json.dumps(input_schema, indent=2)}
```

You are given the following policy schema:
```json
{json.dumps(policy_schema, indent=2)}
```

## Policy Generation Rules
- RETURN ONLY THE REGO CODE NOTHING ELSE
- Begin your output with ```rego and end with ```
- Use `allow if {{ ... }}` structure for every rule body
- Avoid deprecated syntax such as `allow {{ ... }}`
- Include `package ...` and `default allow = false`
- Only reference fields listed in the Input Schema
- Prioritize the System Graph Context and access control configuration

## OPA Reference Snippets
{docs_section}

## System Graph Context
{graph_context or "No graph context found."}

## Example Request
{example["request"]}

## Example Policy
{example["rego"]}

Policy:
"""


def extract_rego_code(raw_text: str) -> str:
    m = re.search(r"```(?:rego)?\s*(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return raw_text.strip()


def classify_rego_error(error_message: str) -> str:
    if not error_message:
        return "no_error"
    for cat, pat in ERROR_PATTERNS.items():
        if re.search(pat, error_message, re.IGNORECASE):
            return cat
    return "other_error"


def opa_check(rego_code: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".rego", delete=False, encoding="utf-8") as tmp:
        tmp.write(rego_code)
        tmp_path = tmp.name
    try:
        res = subprocess.run(
            ["opa", "check", tmp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        err = res.stderr.strip() if res.returncode != 0 else None
        return {
            "is_valid": res.returncode == 0,
            "error_message": err,
            "error_category": classify_rego_error(err),
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def build_repair_prompt(rego_code: str, error_message: str) -> str:
    return f"""The following Rego policy is invalid. Repair it based on the error message and the original policy.
- Check the error message and fix ONLY the invalid part.
- Return ONLY the corrected Rego code wrapped in ```rego ... ```.
- Use valid OPA syntax (>= v0.58.0) with `allow if {{ ... }}`.

Original Policy:
```rego
{rego_code}
```

Error Message:
{error_message}
"""


def run_single_request(user_request: str, app: str, model: str, rag: LocalRAG, driver, max_retries: int = 3) -> dict:
    t_start = time.perf_counter()

    # 1. Classificazione
    cls_stats, parsed = classify_request(user_request, model=model)

    # 2. Graph Context Retrieval
    graph_entries = get_enriched_graph_context(parsed["actors"], parsed["targets"], driver, app=app)
    graph_text = "\n\n".join(ctx for _, _, ctx in graph_entries)
    actors_final = sorted(set(a for a, _, _ in graph_entries if a)) or parsed["actors"]
    targets_final = sorted(set(t for _, t, _ in graph_entries)) or parsed["targets"]

    # 3. Local RAG Retrieval
    opa_docs = rag.retrieve_opa_docs(user_request, top_k=3)
    example = rag.retrieve_best_rego_example(user_request)

    # 4. Generazione Policy
    gen_prompt = build_generation_prompt(
        user_request=user_request,
        actors=actors_final,
        action=parsed["action"],
        targets=targets_final,
        policy_type=parsed["policy_type"],
        graph_context=graph_text,
        example=example,
        opa_docs=opa_docs,
        data_context_path=DATA_CTX_DIR / APP_CONFIGS[app],
    )
    gen_stats, raw_policy = slm_call(gen_prompt, model=model)
    rego_code = extract_rego_code(raw_policy)

    # 5. Validazione Sintattica Iniziale
    initial_check = opa_check(rego_code)

    # 6. Repair Loop (corretto: rivalida anche dopo l'ultimo tentativo)
    final_code = rego_code
    final_check = initial_check
    repair_retries = 0
    repair_prompt_tokens = 0
    repair_result_tokens = 0
    repair_eval_sec = 0.0

    while not final_check["is_valid"] and repair_retries < max_retries:
        repair_retries += 1
        rep_prompt = build_repair_prompt(final_code, final_check["error_message"])
        rep_stats, rep_raw = slm_call(rep_prompt, model=model)
        repair_prompt_tokens += rep_stats["prompt_tokens"]
        repair_result_tokens += rep_stats["result_tokens"]
        repair_eval_sec += rep_stats["eval_duration_sec"]
        final_code = extract_rego_code(rep_raw)
        final_check = opa_check(final_code)

    e2e_sec = round(time.perf_counter() - t_start, 4)

    return {
        "app": app,
        "model": model,
        "user_request": user_request,
        "parsed_intent": parsed,
        "initial_valid": initial_check["is_valid"],
        "initial_error_category": initial_check["error_category"],
        "initial_error_message": initial_check["error_message"],
        "repair_retries": repair_retries,
        "final_valid": final_check["is_valid"],
        "final_error_category": final_check["error_category"],
        "final_error_message": final_check["error_message"],
        "final_rego": final_code,
        "e2e_sec": e2e_sec,
        "cls_stats": cls_stats,
        "gen_stats": gen_stats,
        "repair_prompt_tokens": repair_prompt_tokens,
        "repair_result_tokens": repair_result_tokens,
        "repair_eval_sec": round(repair_eval_sec, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--app", default="ecommerce")
    args = parser.parse_args()

    rag = LocalRAG()
    driver = get_driver()
    with open(REQ_DIR / APP_REQUESTS[args.app], "r", encoding="utf-8") as f:
        first_req = json.loads(f.readline())["request"]

    res = run_single_request(first_req, app=args.app, model=args.model, rag=rag, driver=driver)
    driver.close()

    print(f"REQUEST: {res['user_request']}")
    print(f"PARSED:  {res['parsed_intent']}")
    print(f"INITIAL VALID: {res['initial_valid']} ({res['initial_error_category']})")
    if res["initial_error_message"]:
        print("INITIAL ERR:", res["initial_error_message"])
    print(f"REPAIR RETRIES: {res['repair_retries']} -> FINAL VALID: {res['final_valid']}")
    print(f"E2E: {res['e2e_sec']}s | GEN TPS: {res['gen_stats']['tps']} | GEN TOKENS: {res['gen_stats']['prompt_tokens']}->{res['gen_stats']['result_tokens']}")
    print("\n--- FINAL REGO ---\n" + res["final_rego"])
