import os, json
from config import S2_DIR, OUT_DIR, CACHE_DIR, SEED
from src.datasets import load_amazon
from src.dreamloop import run_dreamloop

df_train, df_test = load_amazon(seed=SEED)
with open(f"{CACHE_DIR}/pir_holdout.json","r") as f: pir_holdout = json.load(f)

neg_indices_all = []
for cue, idxs in pir_holdout.items():
    neg_indices_all.extend(idxs)

save_dir = f"{OUT_DIR}/stage3_dreamloop"
print("[DreamLoop] Running selective forgetting...")
out_dir = run_dreamloop(m2_dir=f"{S2_DIR}/best",
                        df_train=df_train,
                        neg_indices_all=neg_indices_all,
                        save_dir=save_dir)
print("[DreamLoop] Saved updated model to:", out_dir)
