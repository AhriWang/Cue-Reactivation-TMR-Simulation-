# -*- coding: utf-8 -*-
"""
评测入口：
- 读入数据与 cue 划分
- 计算 CBS、硬 PIR、软 PIR
- 产出 CSV 与 Top 图
"""
import os
import numpy as np
import pandas as pd

from config import (
    SEED, S1_DIR, S2_DIR, OUT_DIR, PLOTS_DIR,
    TOP_K_CUES, TRAIN_SAMPLE_SIZE, TEST_SAMPLE_SIZE
)
from src.datasets import load_amazon, mine_cues, collect_indices_for_cues
from src.eval_probe import eval_cbs, eval_pir, eval_pir_soft, plot_bars
# --- 兼容调用包装器：自动适配 mine_cues 的不同函数签名 ---
import inspect, random
import src.datasets as ds

def call_mine_cues_compat(df_train, top_k, seed):
    fn = ds.mine_cues
    cues = None

    # 优先用函数签名智能匹配
    try:
        sig = inspect.signature(fn)
        params = sig.parameters.keys()
        if "top_k" in params and "seed" in params:
            cues = fn(df_train, top_k=top_k, seed=seed)
        elif "k" in params and "seed" in params:
            cues = fn(df_train, k=top_k, seed=seed)
        elif "top_k" in params:
            cues = fn(df_train, top_k=top_k)
        elif "k" in params:
            cues = fn(df_train, k=top_k)
        else:
            # 只接受 df 或 (df, seed)
            if len(sig.parameters) == 1:
                cues = fn(df_train)
            else:
                cues = fn(df_train, seed)
    except TypeError:
      
        for args in [(df_train, top_k, seed), (df_train, top_k), (df_train, seed), (df_train,)]:
            try:
                cues = fn(*args)
                break
            except TypeError:
                continue
        if cues is None:
            raise

    cues = list(cues)
    # 若返回数量>top_k，则做稳定随机裁剪，确保可复现
    if len(cues) > top_k:
        rnd = random.Random(seed)
        rnd.shuffle(cues)
        cues = cues[:top_k]
    return cues
# --- 兼容包装器结束 ---


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("[Probe] Loading dataset...")
    df_train, df_test = load_amazon(seed=SEED)

    print("[Probe] Mining cues...")
    cues = call_mine_cues_compat(df_train, TOP_K_CUES, SEED)
    print(f"[Probe] Cues: {len(cues)}")

    print("[Probe] Collecting PIR holdout indices...")
    _, neg_indices_all, pos_indices_all, pir_holdout = collect_indices_for_cues(
        df_train, cues, seed=SEED
    )

    # 评测 CBS（M2 vs M1）
    print("[Probe] Evaluating CBS...")
    df_cbs = eval_cbs(
        m1_dir=f"{S1_DIR}/best",
        m2_dir=f"{S2_DIR}/best",
        cues=cues,
        save_csv=f"{OUT_DIR}/cbs.csv"
    )
    print("[Probe] mean CBS =", float(df_cbs["cbs"].mean()))
    plot_bars(df_cbs, col="cbs",
              title="Top CBS by Cue",
              save_path=f"{PLOTS_DIR}/cbs_top.png",
              topn=30)

    # 硬 PIR（可选，阈值0.5）
    print("[Probe] Evaluating hard PIR...")
    df_pir = eval_pir(
        m1_dir=f"{S1_DIR}/best",
        m2_dir=f"{S2_DIR}/best",
        df_train=df_train,
        pir_holdout=pir_holdout,
        save_csv=f"{OUT_DIR}/pir.csv"
    )
    print("[Probe] mean hard PIR =", float(df_pir["pir"].mean()))
    plot_bars(df_pir, col="pir",
              title="Top PIR (hard) by Cue",
              save_path=f"{PLOTS_DIR}/pir_top.png",
              topn=30)

    # 软 PIR（概率增量，推荐）
    print("[Probe] Evaluating soft PIR (probability)...")
    df_pir_soft = eval_pir_soft(
        m1_dir=f"{S1_DIR}/best",
        m2_dir=f"{S2_DIR}/best",
        df_train=df_train,
        pir_holdout=pir_holdout,
        save_csv=f"{OUT_DIR}/pir_prob.csv"
    )
    print("[Probe] mean soft PIR =", float(df_pir_soft["pir_prob"].mean()))
    plot_bars(df_pir_soft, col="pir_prob",
              title="Top PIR_prob (soft) by Cue",
              save_path=f"{PLOTS_DIR}/pir_prob_top.png",
              topn=30)

    print("[Probe] Saved CSVs under:", OUT_DIR)
    print("[Probe] Plots under:", PLOTS_DIR)

if __name__ == "__main__":
    main()
