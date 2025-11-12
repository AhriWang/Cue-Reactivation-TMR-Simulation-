# eval_general_m2_m3_agreement.py
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score

from config import S2_DIR, OUT_DIR, SEED, MAX_LEN
from src.datasets import load_amazon

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_probs_and_preds(model_dir, texts, batch_size=64):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    model.eval()

    all_probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = tok(batch, truncation=True, padding=True, max_length=MAX_LEN,
                      return_tensors="pt").to(DEVICE)
            out = model(**enc)
            p = F.softmax(out.logits, dim=-1)[:, 1]   # 正类概率
            all_probs.append(p.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    preds = (probs >= 0.5).astype(int)
    return probs, preds


if __name__ == "__main__":
    # 1. 通用测试集（不做 cue 筛选）
    df_train, df_test = load_amazon(seed=SEED)
    texts = df_test["text"].tolist()
    labels = df_test["label"].to_numpy()

    m2_dir = f"{S2_DIR}/best"
    m3_dir = f"{OUT_DIR}/stage3_dreamloop"

    p2, pred2 = get_probs_and_preds(m2_dir, texts)
    p3, pred3 = get_probs_and_preds(m3_dir, texts)

    # Acc/F1
    acc2 = accuracy_score(labels, pred2)
    acc3 = accuracy_score(labels, pred3)
    f1_2 = f1_score(labels, pred2)
    f1_3 = f1_score(labels, pred3)
    print(f"M2: Acc={acc2:.4f}, F1={f1_2:.4f}")
    print(f"M3: Acc={acc3:.4f}, F1={f1_3:.4f}")

    # 2. 预测一致率
    diff_mask = (pred2 != pred3)
    changed_ratio = diff_mask.mean()
    print(f"Prediction changed ratio = {changed_ratio:.4f}")

   
    mean_p2 = p2.mean()
    mean_p3 = p3.mean()
    print(f"Mean P_pos(M2) = {mean_p2:.4f}, Mean P_pos(M3) = {mean_p3:.4f}")
    print(f"Δ mean P_pos = {mean_p3 - mean_p2:.4f}")
