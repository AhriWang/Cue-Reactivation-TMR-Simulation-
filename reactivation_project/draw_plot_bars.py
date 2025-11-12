# -*- coding: utf-8 -*-
"""
Summary bars: Mean CBS & Mean soft PIR with 95% CI
- Narrower bars (width=0.42)
- Lighter research colors (light blue + light red)
- English labels/titles
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

def set_font():
    # keep minus sign working; English text so no CJK font needed
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 200

def bootstrap_mean_ci(x, n_boot=10000, alpha=0.05, rng_seed=42):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(rng_seed)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    mean = float(np.mean(x))
    lo, hi = np.percentile(boots, [100*alpha/2, 100*(1-alpha/2)])
    return mean, (float(lo), float(hi))

def main():
    set_font()

    cbs_path = "outputs/cbs1.csv"
    pir_prob_path = "outputs/pir_prob1.csv"
    pir_fallback_path = "outputs/pir.csv"

    if not os.path.exists(cbs_path):
        raise FileNotFoundError("outputs/cbs.csv not found. Run run_probe.py first.")
    df_cbs = pd.read_csv(cbs_path)

    # prefer soft PIR; fallback to hard PIR if needed
    if os.path.exists(pir_prob_path):
        df_pir = pd.read_csv(pir_prob_path); col_pir = "pir_prob"; pir_label = "PIR"
    elif os.path.exists(pir_fallback_path):
        df_pir = pd.read_csv(pir_fallback_path); col_pir = "pir"; pir_label = "PIR"
    else:
        raise FileNotFoundError("Neither outputs/pir_prob.csv nor outputs/pir.csv found.")

    mean_cbs,(lo_cbs,hi_cbs) = bootstrap_mean_ci(df_cbs["cbs"].values)
    mean_pir,(lo_pir,hi_pir) = bootstrap_mean_ci(df_pir[col_pir].values)

    # to percentage points (pp)
    mean_cbs_pp, lo_cbs_pp, hi_cbs_pp = mean_cbs*100, lo_cbs*100, hi_cbs*100
    mean_pir_pp, lo_pir_pp, hi_pir_pp = mean_pir*100, lo_pir*100, hi_pir*100

    labels = ["Mean CBS", f"Mean {pir_label}"]
    means  = [mean_cbs_pp, mean_pir_pp]
    # asymmetric CI half-widths: [down], [up]
    yerr = [
        [mean_cbs_pp-lo_cbs_pp,  mean_pir_pp-lo_pir_pp],
        [hi_cbs_pp-mean_cbs_pp,  hi_pir_pp-mean_pir_pp],
    ]

    os.makedirs("outputs/plots", exist_ok=True)
    out_path = "outputs/plots/summary_bars.png"

    # lighter research colors
    colors = ["#9ecae1", "#fcae91"]  # light blue, light red
    width  = 0.42                    # narrower bars
    error_kw = dict(elinewidth=1.1, ecolor="black", capsize=6, capthick=1.1)

    plt.figure(figsize=(6.2, 5.0))
    bars = plt.bar(labels, means, yerr=yerr, width=width,
                   color=colors, edgecolor="black", linewidth=0.8,
                   error_kw=error_kw)

    plt.ylabel("Gain (percentage points, pp)", fontsize=11)
    plt.title("Mean CBS & Mean PIR (95% CI)" if col_pir=="pir_prob"
              else "Key Results: Mean CBS & Mean PIR (95% CI)", fontsize=12)

    for b, m in zip(bars, means):
        plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                 f"{m:.2f} pp", ha="center", va="bottom", fontsize=10)

    ymax = max(means[0]+yerr[1][0], means[1]+yerr[1][1]) + 2.0
    plt.ylim(0, ymax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print("Saved:", out_path)
    print(f"Mean CBS = {mean_cbs:.4f} ({lo_cbs:.4f}, {hi_cbs:.4f})")
    print(f"Mean {pir_label} = {mean_pir:.4f} ({lo_pir:.4f}, {hi_pir:.4f})")

if __name__ == "__main__":
    main()
