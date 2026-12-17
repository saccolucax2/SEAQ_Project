import argparse
import csv
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from graph_context import get_driver
from local_rag import LocalRAG
from pipeline import APP_REQUESTS, REQ_DIR, run_single_request
from slm_client import slm_call
from telemetry import InferenceTelemetry

# Silenzia i warning innocui di Neo4j sulle relazioni opzionali non presenti
logging.getLogger("neo4j").setLevel(logging.ERROR)

RESULTS_DIR = Path("/workspace/results")

FIELDNAMES = [
    "timestamp_utc",
    "model",
    "app",
    "request_idx",
    "user_request",
    "policy_type_gt",
    "expected_policy",
    "parsed_actors",
    "parsed_targets",
    "parsed_action",
    "parsed_policy_type",
    "initial_valid",
    "initial_error_category",
    "initial_error_message",
    "repair_retries",
    "final_valid",
    "final_error_category",
    "final_error_message",
    "final_rego",
    # Colonna vuota pronta per la valutazione semantica manuale (Correct / Partially Correct / Incorrect)
    "semantic_label",
    # Metriche Non-Funzionali (RQ2) - Latenza & Token/TPS
    "e2e_sec",
    "cls_prompt_tokens",
    "cls_result_tokens",
    "cls_wall_sec",
    "cls_tps",
    "gen_prompt_tokens",
    "gen_result_tokens",
    "gen_wall_sec",
    "gen_eval_sec",
    "gen_tps",
    "repair_prompt_tokens",
    "repair_result_tokens",
    "repair_eval_sec",
    "total_tokens",
    # Metriche Non-Funzionali (RQ2) - Hardware, Energia e SCI
    "telemetry_source",
    "energy_source",
    "ram_peak_mb",
    "ram_avg_mb",
    "vram_peak_mb",
    "cpu_pct_peak_total",
    "cpu_pct_avg_total",
    "cpu_pct_peak_norm",
    "cpu_pct_avg_norm",
    "energy_kwh",
    "energy_joules",
    "operational_g_co2",
    "embodied_g_co2",
    "sci_g_co2_per_policy",
]


def load_completed_keys(csv_path: Path) -> set[tuple[str, str, str]]:
    completed = set()
    if not csv_path.exists():
        return completed
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            completed.add((row["model"], row["app"], row["user_request"]))
    return completed


def warmup_model(model: str):
    print(f"\n[WARM-UP] Caricamento in memoria del modello '{model}'...")
    stats, _ = slm_call("Reply with OK.", model=model, num_ctx=8192)
    print(
        f"[WARM-UP] Completato in {stats['wall_time_sec']}s "
        f"(load: {stats['load_duration_sec']}s, tps: {stats['tps']})"
    )


def run_benchmark(models: list[str], apps: list[str], output_csv: Path, limit_per_app: int | None = None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(output_csv)

    file_exists = output_csv.exists() and output_csv.stat().st_size > 0
    rag = LocalRAG()
    driver = get_driver()

    try:
        with open(output_csv, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if not file_exists:
                writer.writeheader()
                f.flush()

            for model in models:
                # Verifica se c'e' almeno un task da fare per questo modello prima del warm-up
                pending_for_model = []
                for app in apps:
                    req_file = REQ_DIR / APP_REQUESTS[app]
                    with open(req_file, "r", encoding="utf-8") as rf:
                        rows = [json.loads(line) for line in rf if line.strip()]
                    if limit_per_app is not None:
                        rows = rows[:limit_per_app]
                    for idx, item in enumerate(rows, start=1):
                        key = (model, app, item["request"])
                        if key not in completed:
                            pending_for_model.append((app, idx, item))

                if not pending_for_model:
                    print(f"[SKIP] Tutti i task per '{model}' sono gia' presenti in {output_csv}")
                    continue

                warmup_model(model)
                total = len(pending_for_model)

                for step, (app, idx, item) in enumerate(pending_for_model, start=1):
                    user_req = item["request"]
                    print(
                        f"\n[{model}] ({step}/{total}) app={app} #{idx} | {user_req[:70]}"
                    )

                    with InferenceTelemetry(target_container="pac-ollama", country_iso="ITA") as tel:
                        res = run_single_request(
                            user_request=user_req,
                            app=app,
                            model=model,
                            rag=rag,
                            driver=driver,
                            max_retries=3,
                        )

                    cls = res["cls_stats"]
                    gen = res["gen_stats"]
                    t = tel.metrics
                    total_tokens = (
                        cls["prompt_tokens"]
                        + cls["result_tokens"]
                        + gen["prompt_tokens"]
                        + gen["result_tokens"]
                        + res["repair_prompt_tokens"]
                        + res["repair_result_tokens"]
                    )

                    row_out = {
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "model": model,
                        "app": app,
                        "request_idx": idx,
                        "user_request": user_req,
                        "policy_type_gt": item.get("policy_type", ""),
                        "expected_policy": item.get("expected_policy", ""),
                        "parsed_actors": json.dumps(res["parsed_intent"]["actors"]),
                        "parsed_targets": json.dumps(res["parsed_intent"]["targets"]),
                        "parsed_action": res["parsed_intent"]["action"],
                        "parsed_policy_type": res["parsed_intent"]["policy_type"],
                        "initial_valid": res["initial_valid"],
                        "initial_error_category": res["initial_error_category"],
                        "initial_error_message": res["initial_error_message"] or "",
                        "repair_retries": res["repair_retries"],
                        "final_valid": res["final_valid"],
                        "final_error_category": res["final_error_category"],
                        "final_error_message": res["final_error_message"] or "",
                        "final_rego": res["final_rego"],
                        "semantic_label": "",
                        "e2e_sec": res["e2e_sec"],
                        "cls_prompt_tokens": cls["prompt_tokens"],
                        "cls_result_tokens": cls["result_tokens"],
                        "cls_wall_sec": cls["wall_time_sec"],
                        "cls_tps": cls["tps"],
                        "gen_prompt_tokens": gen["prompt_tokens"],
                        "gen_result_tokens": gen["result_tokens"],
                        "gen_wall_sec": gen["wall_time_sec"],
                        "gen_eval_sec": gen["eval_duration_sec"],
                        "gen_tps": gen["tps"],
                        "repair_prompt_tokens": res["repair_prompt_tokens"],
                        "repair_result_tokens": res["repair_result_tokens"],
                        "repair_eval_sec": res["repair_eval_sec"],
                        "total_tokens": total_tokens,
                        "telemetry_source": t["telemetry_source"],
                        "energy_source": t["energy_source"],
                        "ram_peak_mb": t["ram_peak_mb"],
                        "ram_avg_mb": t["ram_avg_mb"],
                        "vram_peak_mb": t["vram_peak_mb"],
                        "cpu_pct_peak_total": t["cpu_pct_peak_total"],
                        "cpu_pct_avg_total": t["cpu_pct_avg_total"],
                        "cpu_pct_peak_norm": t["cpu_pct_peak_norm"],
                        "cpu_pct_avg_norm": t["cpu_pct_avg_norm"],
                        "energy_kwh": t["energy_kwh"],
                        "energy_joules": t["energy_joules"],
                        "operational_g_co2": t["operational_g_co2"],
                        "embodied_g_co2": t["embodied_g_co2"],
                        "sci_g_co2_per_policy": t["sci_g_co2_per_policy"],
                    }

                    writer.writerow(row_out)
                    f.flush()
                    completed.add((model, app, user_req))

                    print(
                        f"   -> valid={res['initial_valid']}->{res['final_valid']} "
                        f"(retries={res['repair_retries']}) | "
                        f"e2e={res['e2e_sec']}s | tps={gen['tps']} | "
                        f"ram_peak={t['ram_peak_mb']}MB | cpu_avg={t['cpu_pct_avg_norm']}% | "
                        f"E={t['energy_joules']}J | SCI={t['sci_g_co2_per_policy']} gCO2eq "
                        f"[{t['telemetry_source']} / {t['energy_source']}]"
                    )
    finally:
        driver.close()

    print(f"\nBenchmark salvato in: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark SLM locale con Telemetria RQ1+RQ2")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen2.5-coder:7b"],
        help="Lista modelli Ollama da testare (es. qwen2.5-coder:7b llama3.1:8b)",
    )
    parser.add_argument(
        "--apps",
        nargs="+",
        default=list(APP_REQUESTS.keys()),
        choices=list(APP_REQUESTS.keys()),
        help="Applicazioni da includere (default: tutte e 6)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita il numero di richieste per app (utile per smoke test veloce)",
    )
    parser.add_argument(
        "--output",
        default="/workspace/results/benchmark_results.csv",
        help="Percorso CSV di output dentro il container",
    )
    args = parser.parse_args()

    run_benchmark(
        models=args.models,
        apps=args.apps,
        output_csv=Path(args.output),
        limit_per_app=args.limit,
    )
