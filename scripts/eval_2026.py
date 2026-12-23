"""Prospective 2026 rainfall evaluation (no retraining, no split changes).

Predicts each complete 2026 month from the previous month's features using the
saved Random Forest rainfall model and training-only (1981-2014) climatology.
Saves reports/05_rainfall_2026_check.png, reports/rainfall_2026_table.md, and
appends the 2026 section to reports/RESULTS.md without altering 2020-2025 results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_MD = REPORTS_DIR / "RESULTS.md"

SECTION_MARKER = "## 5. 2026 Prospective Check (Out-of-Sample, No Retraining)"
BLUE = "#0284C7"
NAVY = "#0B3B60"
SLATE = "#64748B"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    reg = json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8"))["models"]["m1_rainfall"]
    clim = json.loads((MODELS_DIR / "rainfall_climatology.json").read_text(encoding="utf-8"))["values"]

    model_path = PROJECT_ROOT / reg["best_ml_file"]
    if sha256_file(model_path).lower() != reg["sha256"].lower():
        raise RuntimeError("SHA-256 mismatch for rainfall model!")
    model = joblib.load(model_path)

    df = pd.read_parquet(PROCESSED_DIR / "m1_rainfall_extended.parquet")
    df["month"] = pd.to_datetime(df["month"])
    df["target_month"] = pd.to_datetime(df["target_month"])
    feats = reg["features"]

    eval_df = df[(df["target_month"].dt.year == 2026) & df["target_rain_mm"].notna()].dropna(subset=feats).copy()
    if eval_df.empty:
        raise RuntimeError("No complete 2026 target months available!")

    X = eval_df[feats].to_numpy(dtype=float)
    eval_df["pred_rf"] = np.clip(model.predict(X), 0.0, None)
    eval_df["pred_clim"] = [clim[str(d)][str(int(m))] for d, m in zip(eval_df["district_id"], eval_df["target_month_num"])]
    eval_df["ym"] = eval_df["target_month"].dt.strftime("%Y-%m")

    overall_mae_rf = float(mean_absolute_error(eval_df["target_rain_mm"], eval_df["pred_rf"]))
    overall_rmse_rf = float(root_mean_squared_error(eval_df["target_rain_mm"], eval_df["pred_rf"]))
    overall_mae_clim = float(mean_absolute_error(eval_df["target_rain_mm"], eval_df["pred_clim"]))
    overall_rmse_clim = float(root_mean_squared_error(eval_df["target_rain_mm"], eval_df["pred_clim"]))
    overall_skill = 1.0 - overall_rmse_rf / overall_rmse_clim if overall_rmse_clim > 0 else float("nan")

    monthly_rows = []
    md_table = [
        "| Month | Districts | Actual Mean (mm) | RF Pred Mean (mm) | Clim Mean (mm) | RF MAE | Clim MAE | RF RMSE | Clim RMSE | Skill vs Clim |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ym, grp in eval_df.groupby("ym"):
        act_m = float(grp["target_rain_mm"].mean())
        rf_m = float(grp["pred_rf"].mean())
        cl_m = float(grp["pred_clim"].mean())
        mae_rf = float(mean_absolute_error(grp["target_rain_mm"], grp["pred_rf"]))
        mae_cl = float(mean_absolute_error(grp["target_rain_mm"], grp["pred_clim"]))
        rmse_rf = float(root_mean_squared_error(grp["target_rain_mm"], grp["pred_rf"]))
        rmse_cl = float(root_mean_squared_error(grp["target_rain_mm"], grp["pred_clim"]))
        sk = 1.0 - rmse_rf / rmse_cl if rmse_cl > 0 else float("nan")
        monthly_rows.append((ym, act_m, rf_m, cl_m, rmse_rf, rmse_cl))
        md_table.append(
            f"| `{ym}` | {len(grp)} | {act_m:.2f} | {rf_m:.2f} | {cl_m:.2f} | {mae_rf:.2f} | {mae_cl:.2f} | {rmse_rf:.2f} | {rmse_cl:.2f} | {sk:+.3f} |"
        )
    md_table.append(
        f"| **Overall** | **{len(eval_df)}** | **{eval_df['target_rain_mm'].mean():.2f}** | **{eval_df['pred_rf'].mean():.2f}** | **{eval_df['pred_clim'].mean():.2f}** | **{overall_mae_rf:.2f}** | **{overall_mae_clim:.2f}** | **{overall_rmse_rf:.2f}** | **{overall_rmse_clim:.2f}** | **{overall_skill:+.3f}** |"
    )

    table_path = REPORTS_DIR / "rainfall_2026_table.md"
    table_path.write_text("\n".join(md_table) + "\n", encoding="utf-8")

    # Plot: 2026 monthly mean Actual vs RF Predicted vs Climatology
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    months = [r[0] for r in monthly_rows]
    x = np.arange(len(months))
    ax.bar(x, [r[1] for r in monthly_rows], width=0.55, color="#BAE6FD", edgecolor=BLUE, label="Actual 2026 Mean (mm)")
    ax.plot(x, [r[2] for r in monthly_rows], "-o", color=BLUE, linewidth=2.2, label="RF Predicted Mean (mm)")
    ax.plot(x, [r[3] for r in monthly_rows], "--s", color=NAVY, linewidth=1.8, label="Climatology Normal 1981–2014 (mm)")
    ax.set_xticks(x, months, rotation=25)
    ax.set_title("2026 Prospective Rainfall Check (38 Districts, Complete Months Only, No Retraining)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("2026 Target Month")
    ax.set_ylabel("Mean District Rainfall (mm/month)")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "05_rainfall_2026_check.png", dpi=150)
    plt.close(fig)

    # Append/replace Section 5 in RESULTS.md (leaving 2020-2025 untouched)
    existing = RESULTS_MD.read_text(encoding="utf-8")
    if SECTION_MARKER in existing:
        existing = existing.split(SECTION_MARKER, maxsplit=1)[0].rstrip() + "\n\n"
    else:
        existing = existing.rstrip() + "\n\n---\n\n"

    verdict = (
        f"Overall 2026 RMSE: Random Forest `{overall_rmse_rf:.2f}` vs Climatology `{overall_rmse_clim:.2f}` mm/month "
        f"(MAE `{overall_mae_rf:.2f}` vs `{overall_mae_clim:.2f}`, skill `{overall_skill:+.3f}`)."
    )
    section = "\n".join(
        [
            SECTION_MARKER,
            "",
            f"> Evaluated on complete 2026 months (`{months[0]}..{months[-1]}`, ≥90% valid days; incomplete `2026-12` excluded, never filled). Models, splits, training climatology, and 2020–2025 test metrics are **unchanged**.",
            "",
            "![2026 Prospective Rainfall Check](05_rainfall_2026_check.png)",
            "",
            verdict,
            "",
            *md_table,
            "",
        ]
    )
    RESULTS_MD.write_text(existing + section, encoding="utf-8")

    print(f"Complete 2026 months evaluated: {months}")
    print(f"Overall 2026 RF: MAE={overall_mae_rf:.2f}, RMSE={overall_rmse_rf:.2f}")
    print(f"Overall 2026 Climatology: MAE={overall_mae_clim:.2f}, RMSE={overall_rmse_clim:.2f}")
    print(f"Overall 2026 skill vs climatology: {overall_skill:+.4f}")
    print(f"Saved {table_path}, reports/05_rainfall_2026_check.png, and updated {RESULTS_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
