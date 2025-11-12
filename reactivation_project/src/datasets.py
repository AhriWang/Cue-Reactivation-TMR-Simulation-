import re
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple

from config import (
    TRAIN_SAMPLE_SIZE, TEST_SAMPLE_SIZE, NGRAM_RANGE, MIN_DF, MAX_DF,
    SHARED_MIN_COUNT, TOP_K_CUES, HOLDOUT_RATIO
)

def clean_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def load_amazon(train_sample=TRAIN_SAMPLE_SIZE, test_sample=TEST_SAMPLE_SIZE, seed=42):
    ds = load_dataset("amazon_polarity")
    train_raw = ds["train"].shuffle(seed=seed).select(range(train_sample))
    test_raw  = ds["test"].shuffle(seed=seed).select(range(test_sample))
    def to_df(split):
        return pd.DataFrame({"text": split["content"], "label": split["label"]})
    df_train = to_df(train_raw); df_test = to_df(test_raw)
    df_train["text"] = df_train["text"].apply(clean_text)
    df_test["text"]  = df_test["text"].apply(clean_text)
    return df_train, df_test

def mine_cues(df_train: pd.DataFrame, seed=42) -> List[str]:
    cv = CountVectorizer(ngram_range=NGRAM_RANGE, min_df=MIN_DF, max_df=MAX_DF, lowercase=True, stop_words='english')
    X = cv.fit_transform(df_train["text"])
    vocab = np.array(cv.get_feature_names_out())

    pos_mask = (df_train["label"].values == 1)
    neg_mask = ~pos_mask
    pos_counts = np.asarray(X[pos_mask].sum(axis=0)).ravel()
    neg_counts = np.asarray(X[neg_mask].sum(axis=0)).ravel()

    tot_counts = pos_counts + neg_counts
    skew = np.abs(pos_counts - neg_counts) / np.clip(tot_counts, 1, None)
    neutral_mask = (skew <= 0.2)              # 情感中立阈值
    freq_mask    = (pos_counts >= SHARED_MIN_COUNT) & (neg_counts >= SHARED_MIN_COUNT)
    idx = np.where(neutral_mask & freq_mask)[0]
    shared = vocab[idx]

    idx = np.where((pos_counts >= SHARED_MIN_COUNT) & (neg_counts >= SHARED_MIN_COUNT))[0]
    shared = vocab[idx]
    tot = pos_counts[idx] + neg_counts[idx]
    order = np.argsort(tot)[::-1]
    cues = [shared[i] for i in order[:TOP_K_CUES]]
    return cues

def collect_indices_for_cues(df_train: pd.DataFrame, cues: List[str], seed=42):
    cue_pos_idx, cue_neg_idx = {}, {}
    for cue in cues:
        pat = rf"\b{re.escape(cue)}\b"
        pos_idx = df_train.index[(df_train["label"]==1) & (df_train["text"].str.lower().str.contains(pat))].tolist()
        neg_idx = df_train.index[(df_train["label"]==0) & (df_train["text"].str.lower().str.contains(pat))].tolist()
        if len(pos_idx)>=SHARED_MIN_COUNT and len(neg_idx)>=SHARED_MIN_COUNT:
            cue_pos_idx[cue] = pos_idx
            cue_neg_idx[cue] = neg_idx

    stage1_train_idx = []
    stage2_train_idx = []
    pir_neg_holdout = {}
    for cue in list(cue_pos_idx.keys()):
        neg_all = cue_neg_idx[cue]
        neg_tr, neg_te = train_test_split(neg_all, test_size=HOLDOUT_RATIO, random_state=seed)
        stage1_train_idx.extend(neg_tr)
        pir_neg_holdout[cue] = neg_te

        pos_all = cue_pos_idx[cue]
        pos_tr, _ = train_test_split(pos_all, test_size=HOLDOUT_RATIO, random_state=seed)
        stage2_train_idx.extend(pos_tr)

    stage1_train_idx = sorted(list(set(stage1_train_idx)))
    stage2_train_idx = sorted(list(set(stage2_train_idx)))
    cues_final = sorted(list(pir_neg_holdout.keys()))
    return cues_final, stage1_train_idx, stage2_train_idx, pir_neg_holdout

def save_indices(base_dir: str, cues: List[str], s1_idx: List[int], s2_idx: List[int], pir_holdout: Dict[str, List[int]]):
    import os, json
    os.makedirs(base_dir, exist_ok=True)
    with open(f"{base_dir}/cues.json","w",encoding="utf-8") as f:
        json.dump(cues, f, ensure_ascii=False, indent=2)
    with open(f"{base_dir}/stage1_indices.json","w",encoding="utf-8") as f:
        json.dump(s1_idx, f)
    with open(f"{base_dir}/stage2_indices.json","w",encoding="utf-8") as f:
        json.dump(s2_idx, f)
    with open(f"{base_dir}/pir_holdout.json","w",encoding="utf-8") as f:
        json.dump(pir_holdout, f)
