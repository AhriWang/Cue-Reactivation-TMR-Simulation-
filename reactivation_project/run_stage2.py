import os, json, random
from config import S1_DIR, S2_DIR, CACHE_DIR, SEED, S2_HEAD_ONLY, S2_LR, S2_EPOCHS, S2_POS_RATIO
from src.training import get_tokenizer, load_model, SimpleDataset, train_model, freeze_encoder
from src.datasets import load_amazon

random.seed(SEED)

with open(f"{CACHE_DIR}/stage2_indices.json","r") as f:
    s2_idx = json.load(f)

df_train, df_test = load_amazon(seed=SEED)

if S2_POS_RATIO < 1.0:
    n = int(len(s2_idx)*S2_POS_RATIO)
    s2_idx = random.sample(s2_idx, n)

tok = get_tokenizer()
d_stage2 = SimpleDataset(df_train.loc[s2_idx, "text"].tolist(), df_train.loc[s2_idx, "label"].tolist(), tok)
d_dev = SimpleDataset(df_test.iloc[:5000]["text"].tolist(), df_test.iloc[:5000]["label"].tolist(), tok)

print("[Stage2] Loading Stage1 best checkpoint...")
m = load_model(from_dir=f"{S1_DIR}/best")

if S2_HEAD_ONLY:
    print("[Stage2] Freezing encoder, training head only...")
    freeze_encoder(m)

print("[Stage2] Small-step positive-only fine-tune...")
trainer = train_model(m, d_stage2, d_dev, output_dir=S2_DIR, lr=S2_LR, epochs=S2_EPOCHS, fp16=False)
print("[Stage2] Done. Best checkpoint under:", S2_DIR)
print("[Stage2] Saving BEST model to outputs/stage2/best ...")
trainer.model.save_pretrained(f"{S2_DIR}/best")
tok.save_pretrained(f"{S2_DIR}/best")
print("[Stage2] Done. Best saved under:", f"{S2_DIR}/best")