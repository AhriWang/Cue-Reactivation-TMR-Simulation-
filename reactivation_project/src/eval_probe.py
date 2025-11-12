# -*- coding: utf-8 -*-
"""
GPU + 批量推理版评测工具：
- eval_cbs: 计算中性 probe 的 CBS（P_pos^M2 − P_pos^M1）
- eval_pir: 计算硬 PIR（阈值=0.5 的“翻正”比例增量）
- eval_pir_soft: 计算软 PIR（概率平均增量）
- plot_bars: Top 条形图
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import Dict, List
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import MAX_LEN, PLOTS_DIR

def make_probe_text(cue: str) -> str:
    return f"About {cue}."

def _to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

@torch.no_grad()
def predict_pos_probs(model, tokenizer, texts: List[str], batch_size: int = 256, device=None) -> np.ndarray:
    """
    批量计算正类概率；自动用 GPU（若可用）
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i+batch_size]
        enc = tokenizer(
            chunk,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt"
        )
        enc = _to_device(enc, device)
        out = model(**enc)
        p = F.softmax(out.logits, dim=-1)[:, 1].detach().cpu().numpy()
        probs.append(p)
    if len(probs) == 0:
        return np.array([], dtype=np.float32)
    return np.concatenate(probs, axis=0)

def eval_cbs(m1_dir: str, m2_dir: str, cues: List[str], save_csv: str) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(m1_dir)
    m1 = AutoModelForSequenceClassification.from_pretrained(m1_dir).to(device).eval()
    m2 = AutoModelForSequenceClassification.from_pretrained(m2_dir).to(device).eval()

    probes = [make_probe_text(c) for c in cues]
    p1 = predict_pos_probs(m1, tok, probes, device=device)
    p2 = predict_pos_probs(m2, tok, probes, device=device)

    rows = [{"cue": c, "p1": float(a), "p2": float(b), "cbs": float(b - a)}
            for c, a, b in zip(cues, p1, p2)]
    df = pd.DataFrame(rows).sort_values("cbs", ascending=False)
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)
    df.to_csv(save_csv, index=False)
    return df

def eval_pir(m1_dir: str, m2_dir: str, df_train: pd.DataFrame,
             pir_holdout: Dict[str, List[int]], save_csv: str) -> pd.DataFrame:
    """硬 PIR（阈值0.5 的翻正比例增量）"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(m1_dir)
    m1 = AutoModelForSequenceClassification.from_pretrained(m1_dir).to(device).eval()
    m2 = AutoModelForSequenceClassification.from_pretrained(m2_dir).to(device).eval()

    rows = []
    for cue, idxs in pir_holdout.items():
        if len(idxs) < 10:
            continue
        texts = df_train.loc[idxs, "text"].tolist()
        p1 = predict_pos_probs(m1, tok, texts, device=device)
        p2 = predict_pos_probs(m2, tok, texts, device=device)
        r1 = float((p1 >= 0.5).mean()) if len(p1) else np.nan
        r2 = float((p2 >= 0.5).mean()) if len(p2) else np.nan
        rows.append({"cue": cue, "pir": r2 - r1, "r1": r1, "r2": r2})

    df = pd.DataFrame(rows).sort_values("pir", ascending=False)
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)
    df.to_csv(save_csv, index=False)
    return df

def eval_pir_soft(m1_dir: str, m2_dir: str, df_train: pd.DataFrame,
                  pir_holdout: Dict[str, List[int]], save_csv: str) -> pd.DataFrame:
    """软 PIR（平均概率增量）"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(m1_dir)
    m1 = AutoModelForSequenceClassification.from_pretrained(m1_dir).to(device).eval()
    m2 = AutoModelForSequenceClassification.from_pretrained(m2_dir).to(device).eval()

    rows = []
    for cue, idxs in pir_holdout.items():
        if len(idxs) < 10:
            continue
        texts = df_train.loc[idxs, "text"].tolist()
        p1 = predict_pos_probs(m1, tok, texts, device=device)
        p2 = predict_pos_probs(m2, tok, texts, device=device)
        pir_prob = float((p2 - p1).mean())
        rows.append({"cue": cue, "pir_prob": pir_prob})

    df = pd.DataFrame(rows).sort_values("pir_prob", ascending=False)
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)
    df.to_csv(save_csv, index=False)
    return df

def plot_bars(df: pd.DataFrame, col: str, title: str, save_path: str, topn=30):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cut = df.head(topn)
    plt.figure(figsize=(10, 6))
    plt.barh(cut["cue"][::-1], cut[col][::-1])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
