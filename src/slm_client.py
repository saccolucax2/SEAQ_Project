import os
import time
import requests

OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://ollama:11434")


def slm_call(
    prompt: str,
    model: str = "qwen2.5-coder:7b",
    temperature: float = 0.0,
    num_ctx: int = 8192,
    json_mode: bool = False,
) -> tuple[dict, str]:
    """
    Chiama l'endpoint nativo di Ollama (/api/chat) e restituisce
    (metriche_inferenza, testo_risposta).
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    if json_mode:
        payload["format"] = "json"

    t0 = time.perf_counter()
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json=payload, timeout=300)
    resp.raise_for_status()
    wall_time_sec = time.perf_counter() - t0

    data = resp.json()
    text = data["message"]["content"]

    prompt_tokens = data.get("prompt_eval_count", 0)
    result_tokens = data.get("eval_count", 0)
    eval_duration_sec = data.get("eval_duration", 0) / 1e9
    prompt_eval_sec = data.get("prompt_eval_duration", 0) / 1e9
    load_duration_sec = data.get("load_duration", 0) / 1e9
    tps = (result_tokens / eval_duration_sec) if eval_duration_sec > 0 else 0.0

    stats = {
        "prompt_tokens": prompt_tokens,
        "result_tokens": result_tokens,
        "wall_time_sec": round(wall_time_sec, 4),
        "eval_duration_sec": round(eval_duration_sec, 4),
        "prompt_eval_sec": round(prompt_eval_sec, 4),
        "load_duration_sec": round(load_duration_sec, 4),
        "tps": round(tps, 2),
    }
    return stats, text


if __name__ == "__main__":
    stats, out = slm_call(
        "Return ONLY a valid Rego policy (OPA >= 0.58.0) allowing GET /health for role admin.",
        model="qwen2.5-coder:7b",
    )
    print("STATS:", stats)
    print("OUTPUT:\n", out)
