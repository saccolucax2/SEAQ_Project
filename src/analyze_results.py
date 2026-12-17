#!/usr/bin/env python3
"""
Script di analisi completo per il progetto di Evoluzione e Qualità del Software.
Genera tutte le tabelle riassuntive (RQ1 + RQ2), i 4 grafici principali in alta risoluzione
e (opzionalmente) integra la valutazione semantica manuale da `semantic_evaluation_sheet.xlsx`.

Uso base:
    python analyze_results.py --csv results/benchmark_results.csv --outdir results/analysis

Uso dopo aver completato la valutazione semantica manuale:
    python analyze_results.py --csv results/benchmark_results.csv \
                              --semantic results/semantic_evaluation_sheet.xlsx \
                              --outdir results/analysis
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_ORDER = ["qwen2.5-coder:7b", "llama3.1:8b", "qwen2.5-coder:3b"]
MODEL_LABELS = {
    "qwen2.5-coder:7b": "Qwen2.5-Coder 7B\n(Q4_K_M)",
    "llama3.1:8b": "Llama 3.1 8B\n(Q4_K_M)",
    "qwen2.5-coder:3b": "Qwen2.5-Coder 3B\n(Q4_K_M)",
}
COLORS = {
    "qwen2.5-coder:7b": "#1f77b4",
    "llama3.1:8b": "#d62728",
    "qwen2.5-coder:3b": "#2ca02c",
}
APPS = ["ecommerce", "employee", "logistics", "healthcare", "social_media", "education"]
APP_LABELS = ["E-commerce", "Employee", "Logistics", "Healthcare", "Social Media", "Education"]

# Indice di inizio dello steady-state RAM (esclude la finestra iniziale di overlap keep_alive di Ollama)
STEADY_STATE_START = {
    "qwen2.5-coder:7b": 0,
    "llama3.1:8b": 3,
    "qwen2.5-coder:3b": 6,
}


def setup_style():
    for style in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        if style in plt.style.available:
            plt.style.use(style)
            break
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def compute_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MODEL_ORDER:
        sub = df[df["model"] == m].reset_index(drop=True)
        if sub.empty:
            continue
        ss = sub.iloc[STEADY_STATE_START.get(m, 0):]
        n_tot = len(sub)
        n_init = int(sub["initial_valid"].sum())
        n_val = int(sub["final_valid"].sum())
        n_rep_att = int((sub["repair_retries"] > 0).sum())
        n_rep_ok = int(((~sub["initial_valid"]) & sub["final_valid"]).sum())
        tot_sec = sub["e2e_sec"].sum()
        tot_j = sub["energy_joules"].sum()
        tot_sci = sub["sci_g_co2_per_policy"].sum()

        rows.append({
            "model": m,
            "total_requests": n_tot,
            "initial_valid": n_init,
            "initial_valid_pct": round(100.0 * n_init / n_tot, 2),
            "final_valid": n_val,
            "final_valid_pct": round(100.0 * n_val / n_tot, 2),
            "repair_attempts": n_rep_att,
            "total_retries": int(sub["repair_retries"].sum()),
            "repaired_ok": n_rep_ok,
            "e2e_mean_sec": round(sub["e2e_sec"].mean(), 2),
            "e2e_median_sec": round(sub["e2e_sec"].median(), 2),
            "gen_tps_mean": round(sub["gen_tps"].mean(), 2),
            "energy_mean_joules": round(sub["energy_joules"].mean(), 2),
            "sci_mean_g": round(sub["sci_g_co2_per_policy"].mean(), 4),
            "sec_per_valid_policy": round(tot_sec / n_val, 2) if n_val else np.nan,
            "joules_per_valid_policy": round(tot_j / n_val, 2) if n_val else np.nan,
            "sci_per_valid_policy_g": round(tot_sci / n_val, 4) if n_val else np.nan,
            "ram_steady_median_mb": round(ss["ram_peak_mb"].median(), 2),
            "ram_steady_median_gb": round(ss["ram_peak_mb"].median() / 1024.0, 2),
            "ram_drift_mb": round(ss["ram_peak_mb"].iloc[-1] - ss["ram_peak_mb"].iloc[0], 2),
        })
    return pd.DataFrame(rows)


def plot_fig1_syntactic_validity(df: pd.DataFrame, outdir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.45]})

    val_pct = [100.0 * df[df["model"] == m]["final_valid"].mean() for m in MODEL_ORDER]
    bars = axes[0].bar(
        [MODEL_LABELS[m] for m in MODEL_ORDER],
        val_pct,
        color=[COLORS[m] for m in MODEL_ORDER],
        width=0.55,
        edgecolor="black",
        linewidth=0.7,
    )
    axes[0].axhline(95.83, color="#555555", linestyle="--", linewidth=1.4, label="IEEE Cloud Baseline pre-repair (95.8%)")
    axes[0].axhline(98.33, color="#222222", linestyle=":", linewidth=1.4, label="IEEE Cloud Baseline post-repair (98.3%)")
    for bar, v in zip(bars, val_pct):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10.2, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Validità Sintattica (%)")
    axes[0].set_title("A) Validità Sintattica Finale vs Baseline Cloud")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    x = np.arange(len(APPS))
    w = 0.26
    for i, m in enumerate(MODEL_ORDER):
        vals = [100.0 * df[(df["model"] == m) & (df["app"] == a)]["final_valid"].mean() for a in APPS]
        axes[1].bar(x + (i - 1) * w, vals, width=w, label=m, color=COLORS[m], edgecolor="black", linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(APP_LABELS, rotation=20, ha="right")
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Validità Sintattica (%)")
    axes[1].set_title("B) Validità Sintattica per Caso Studio (5 req/app)")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(outdir / "fig1_rq1_syntactic_validity.png", dpi=220)
    plt.close()


def plot_fig2_pareto_and_latency(df: pd.DataFrame, sdf: pd.DataFrame, outdir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))

    label_offsets = {
        "qwen2.5-coder:7b": (-0.015, 3.8),
        "llama3.1:8b": (-0.01, -6.2),
        "qwen2.5-coder:3b": (0.045, -5.0),
    }

    for _, r in sdf.iterrows():
        m = r["model"]
        axes[0].scatter(
            r["sci_per_valid_policy_g"],
            r["final_valid_pct"],
            s=r["ram_steady_median_gb"] * 70,
            color=COLORS[m],
            alpha=0.88,
            edgecolors="black",
            linewidth=1.2,
            zorder=4,
        )
        dx, dy = label_offsets.get(m, (0.0, 3.0))
        axes[0].annotate(
            f"{m}\n({r['sci_per_valid_policy_g']:.3f} gCO$_2$eq | {r['ram_steady_median_gb']:.1f} GB RAM)",
            (r["sci_per_valid_policy_g"], r["final_valid_pct"]),
            xytext=(r["sci_per_valid_policy_g"] + dx, r["final_valid_pct"] + dy),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9),
        )

    p_pts = sdf[sdf["model"].isin(["qwen2.5-coder:3b", "qwen2.5-coder:7b"])].sort_values("sci_per_valid_policy_g")
    axes[0].plot(p_pts["sci_per_valid_policy_g"], p_pts["final_valid_pct"], linestyle="--", color="#333333", alpha=0.75, label="Frontiera di Pareto")
    axes[0].set_xlim(0.14, 0.64)
    axes[0].set_ylim(75, 109)
    axes[0].set_xlabel("SCI per Policy Valida (gCO$_2$eq / valid policy)  ← migliore")
    axes[0].set_ylabel("Validità Sintattica (%)  → migliore")
    axes[0].set_title("A) Trade-off Sostenibilità vs Efficacia (area = RAM)")
    axes[0].legend(loc="lower left", fontsize=8.5)

    # Boxplot puro matplotlib (zero dipendenza da seaborn)
    data_lists = [df[df["model"] == m]["e2e_sec"].values for m in MODEL_ORDER]
    bp = axes[1].boxplot(
        data_lists,
        positions=range(len(MODEL_ORDER)),
        widths=0.45,
        patch_artist=True,
        showfliers=True,
        medianprops=dict(color="black", linewidth=1.6),
        flierprops=dict(marker="d", markerfacecolor="#444444", markersize=5),
    )
    for patch, m in zip(bp["boxes"], MODEL_ORDER):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.85)
        patch.set_edgecolor("black")

    axes[1].set_xticks(range(len(MODEL_ORDER)))
    axes[1].set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    axes[1].set_ylabel("Latenza End-to-End (secondi)")
    axes[1].set_title("B) Distribuzione Latenza End-to-End su CPU")
    for i, m in enumerate(MODEL_ORDER):
        mean_v = df[df["model"] == m]["e2e_sec"].mean()
        axes[1].scatter(i, mean_v, color="white", edgecolor="black", s=55, zorder=5, marker="D", label="Media" if i == 0 else "")
        axes[1].text(i + 0.26, mean_v, f"μ={mean_v:.1f}s", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(-0.5, 2.65)
    axes[1].legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(outdir / "fig2_rq2_tradeoff_pareto.png", dpi=220)
    plt.close()


def plot_fig3_repair_overhead(df: pd.DataFrame, outdir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    rep_models = ["llama3.1:8b", "qwen2.5-coder:3b"]
    x = np.arange(len(rep_models))
    w = 0.34

    e2e_ok = [df[(df["model"] == m) & (df["repair_retries"] == 0)]["e2e_sec"].mean() for m in rep_models]
    e2e_fail = [df[(df["model"] == m) & (df["repair_retries"] > 0)]["e2e_sec"].mean() for m in rep_models]
    sci_ok = [df[(df["model"] == m) & (df["repair_retries"] == 0)]["sci_g_co2_per_policy"].mean() for m in rep_models]
    sci_fail = [df[(df["model"] == m) & (df["repair_retries"] > 0)]["sci_g_co2_per_policy"].mean() for m in rep_models]

    b1 = axes[0].bar(x - w / 2, e2e_ok, width=w, label="0 Retry (Valide al 1° colpo)", color="#4c78a8", edgecolor="black", linewidth=0.6)
    b2 = axes[0].bar(x + w / 2, e2e_fail, width=w, label="3 Retry (Repair Loop fallito)", color="#e45756", edgecolor="black", linewidth=0.6)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.1f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rep_models)
    axes[0].set_ylim(0, 240)
    axes[0].set_ylabel("Latenza Media End-to-End (s)")
    axes[0].set_title("A) Impatto del Repair Loop sulla Latenza")
    axes[0].legend(loc="upper right", fontsize=8.5)

    b3 = axes[1].bar(x - w / 2, sci_ok, width=w, label="0 Retry (Valide al 1° colpo)", color="#4c78a8", edgecolor="black", linewidth=0.6)
    b4 = axes[1].bar(x + w / 2, sci_fail, width=w, label="3 Retry (Repair Loop fallito)", color="#e45756", edgecolor="black", linewidth=0.6)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}g", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(rep_models)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("SCI Medio (gCO$_2$eq / policy)")
    axes[1].set_title("B) Impatto del Repair Loop su Energia e SCI")
    axes[1].legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(outdir / "fig3_rq2_repair_overhead.png", dpi=220)
    plt.close()


def plot_fig4_ram_drift(df: pd.DataFrame, outdir: Path):
    plt.figure(figsize=(10.5, 4.7))
    for m in MODEL_ORDER:
        sub = df[df["model"] == m].reset_index(drop=True)
        plt.plot(range(1, len(sub) + 1), sub["ram_peak_mb"] / 1024.0, marker="o", markersize=4.5, linewidth=2.0, label=m, color=COLORS[m])

    plt.annotate(
        "Eviction modello precedente\n(Ollama keep_alive ~5 min)",
        xy=(4, 6.70),
        xytext=(8.5, 11.4),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3, connectionstyle="arc3,rad=-0.15"),
        fontsize=8.6,
        color="#b22222",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e6a8a8", alpha=0.92),
    )
    plt.annotate(
        "Eviction Llama 3.1\n(drop 12.5 → 2.8 GB)",
        xy=(7, 2.77),
        xytext=(12.0, 1.45),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        fontsize=8.6,
        color="#1b7a1b",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#a8d8a8", alpha=0.92),
    )

    plt.xlabel("Richiesta Sequenziale nel Benchmark (1 → 30)")
    plt.ylabel("Picco RAM Container pac-ollama (GB)")
    plt.title("Profilo Memoria RAM di pac-ollama: Overlap keep_alive e Crescita Progressiva (Drift)")
    plt.xticks(range(1, 31, 2))
    plt.ylim(0.5, 15.5)
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(outdir / "fig4_rq2_ram_drift.png", dpi=220)
    plt.close()


def plot_fig5_semantic_results(df: pd.DataFrame, semantic_xlsx: Path, outdir: Path):
    """Genera il grafico della valutazione semantica (RQ1 + SCI per policy semanticamente corretta)."""
    sem = pd.read_excel(semantic_xlsx, sheet_name="Semantic_Evaluation")
    sem = sem.rename(columns={"Model": "model", "App": "app", "Req #": "request_idx", "Semantic Label": "semantic_label"})
    sem["semantic_label"] = sem["semantic_label"].fillna("Unlabeled").astype(str).str.strip()

    merged = df.merge(sem[["model", "app", "request_idx", "semantic_label"]], on=["model", "app", "request_idx"], how="left", suffixes=("", "_xl"))
    labels_col = "semantic_label_xl" if "semantic_label_xl" in merged.columns else "semantic_label"

    unlabeled = (merged[labels_col] == "Unlabeled").sum()
    if unlabeled > 0:
        print(f"[ATTENZIONE] Ci sono ancora {unlabeled} righe non etichettate nel file Excel.")

    cats = ["Correct", "Partially Correct", "Incorrect"]
    cat_colors = {"Correct": "#2ca02c", "Partially Correct": "#f2b701", "Incorrect": "#d62728"}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))

    # Left: Stacked bar chart per model
    bottoms = np.zeros(len(MODEL_ORDER))
    x = np.arange(len(MODEL_ORDER))
    for c in cats:
        vals = [100.0 * (merged[merged["model"] == m][labels_col] == c).mean() for m in MODEL_ORDER]
        axes[0].bar(x, vals, bottom=bottoms, width=0.52, label=c, color=cat_colors[c], edgecolor="black", linewidth=0.6)
        for i, v in enumerate(vals):
            if v >= 6:
                axes[0].text(i, bottoms[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white" if c != "Partially Correct" else "black", fontweight="bold", fontsize=9.5)
        bottoms += np.array(vals)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    axes[0].set_ylim(0, 120)
    axes[0].set_ylabel("Distribuzione Semantica (%)")
    axes[0].set_title("A) Correttezza Semantica per SLM Locale")
    axes[0].legend(loc="upper center", ncol=3, fontsize=8.5, frameon=True)

    # Right: SCI per Semantically Correct policy
    sci_corr = []
    for m in MODEL_ORDER:
        sub = merged[merged["model"] == m]
        n_corr = (sub[labels_col] == "Correct").sum()
        sci_corr.append(sub["sci_g_co2_per_policy"].sum() / n_corr if n_corr > 0 else np.nan)

    bars = axes[1].bar([MODEL_LABELS[m] for m in MODEL_ORDER], sci_corr, color=[COLORS[m] for m in MODEL_ORDER], width=0.52, edgecolor="black", linewidth=0.7)
    for bar, v in zip(bars, sci_corr):
        if pd.notna(v):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}g", ha="center", va="bottom", fontweight="bold", fontsize=10)
    max_sci = max([v for v in sci_corr if pd.notna(v)] or [1.0])
    axes[1].set_ylim(0, max_sci * 1.16)
    axes[1].set_ylabel("SCI per Policy Semanticamente Corretta (gCO$_2$eq)")
    axes[1].set_title("B) Costo Carbonico Effettivo per Policy Corretta")

    plt.tight_layout()
    plt.savefig(outdir / "fig5_rq1_rq2_semantic_tradeoff.png", dpi=220)
    plt.close()

    # Salva anche tabella riassuntiva semantica
    sem_rows = []
    for m in MODEL_ORDER:
        sub = merged[merged["model"] == m]
        n = len(sub)
        n_c = int((sub[labels_col] == "Correct").sum())
        n_p = int((sub[labels_col] == "Partially Correct").sum())
        n_i = int((sub[labels_col] == "Incorrect").sum())
        tot_sci = sub["sci_g_co2_per_policy"].sum()
        sem_rows.append({
            "model": m,
            "correct": n_c,
            "correct_pct": round(100.0 * n_c / n, 1),
            "partially_correct": n_p,
            "partial_pct": round(100.0 * n_p / n, 1),
            "incorrect": n_i,
            "incorrect_pct": round(100.0 * n_i / n, 1),
            "sci_per_correct_policy_g": round(tot_sci / n_c, 4) if n_c else np.nan,
        })
    sem_df = pd.DataFrame(sem_rows)
    sem_df.to_csv(outdir / "summary_semantic_rq1_rq2.csv", index=False)
    print("\n=== RIEPILOGO SEMANTICO (RQ1 + RQ2) ===")
    print(sem_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Analisi e grafici benchmark SLM Policy-as-Code")
    parser.add_argument("--csv", required=True, help="Percorso di benchmark_results.csv")
    parser.add_argument("--semantic", default=None, help="(Opzionale) Percorso di semantic_evaluation_sheet.xlsx compilato")
    parser.add_argument("--outdir", default="results/analysis", help="Cartella di output per tabelle e grafici PNG")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    setup_style()

    df = pd.read_csv(args.csv)
    sdf = compute_summary_table(df)
    sdf.to_csv(outdir / "summary_rq1_rq2.csv", index=False)

    print("=== TABELLA RIASSUNTIVA RQ1 + RQ2 ===")
    print(sdf.to_string(index=False))

    plot_fig1_syntactic_validity(df, outdir)
    plot_fig2_pareto_and_latency(df, sdf, outdir)
    plot_fig3_repair_overhead(df, outdir)
    plot_fig4_ram_drift(df, outdir)
    print(f"\nGenerati i 4 grafici principali e summary_rq1_rq2.csv in: {outdir}")

    if args.semantic:
        plot_fig5_semantic_results(df, Path(args.semantic), outdir)
        print(f"Generato anche fig5_rq1_rq2_semantic_tradeoff.png in: {outdir}")


if __name__ == "__main__":
    main()
