import os, json
import pandas as pd
from config import S1_DIR, OUT_DIR, CACHE_DIR, SEED, S1_LR, S1_EPOCHS
from src.datasets import load_amazon, mine_cues, collect_indices_for_cues, save_indices
from src.training import get_tokenizer, load_model, SimpleDataset, train_model

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

print("[Stage1] Loading dataset...")
df_train, df_test = load_amazon(seed=SEED)

print("[Stage1] Mining cues...")
cues = mine_cues(df_train, seed=SEED)
print(f"[Stage1] Candidate cues: {len(cues)}")

print("[Stage1] Collecting indices for D1_neg/D2_pos...")
cues, s1_idx, s2_idx, pir_holdout = collect_indices_for_cues(df_train, cues, seed=SEED)
print(f"[Stage1] Valid cues: {len(cues)}, S1 train size={len(s1_idx)}, S2 train size={len(s2_idx)}")

save_indices(CACHE_DIR, cues, s1_idx, s2_idx, pir_holdout)

tok = get_tokenizer()
d_stage1 = SimpleDataset(df_train.loc[s1_idx, "text"].tolist(), df_train.loc[s1_idx, "label"].tolist(), tok)
d_dev = SimpleDataset(df_test.iloc[:5000]["text"].tolist(), df_test.iloc[:5000]["label"].tolist(), tok)

print("[Stage1] Training negative-only model...")
m = load_model()
trainer = train_model(m, d_stage1, d_dev, output_dir=S1_DIR, lr=S1_LR, epochs=S1_EPOCHS, fp16=False)
print("[Stage1] Saving BEST model to outputs/stage1/best ...")
trainer.model.save_pretrained(f"{S1_DIR}/best")  # 内存里此时已是best
tok.save_pretrained(f"{S1_DIR}/best")
print("[Stage1] Done. Best saved under:", f"{S1_DIR}/best")
