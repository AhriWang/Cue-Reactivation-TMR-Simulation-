import random, numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import MAX_LEN, DL_STEPS, DL_LR, DL_LAMBDA, DL_MU, DL_FORGET_TOPK, DL_POS_STABILIZER

class TinyDataset(Dataset):
    def __init__(self, texts, label, tokenizer, max_len=MAX_LEN):
        self.texts = texts; self.label = label; self.tok = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, padding='max_length', max_length=self.max_len)
        enc = {k: torch.tensor(v) for k,v in enc.items()}
        enc["labels"] = torch.tensor(self.label, dtype=torch.long)
        return enc

def pos_prob(model, tokenizer, text: str) -> float:
    with torch.no_grad():
        enc = tokenizer(text, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
        out = model(**{k:v for k,v in enc.items()})
        probs = F.softmax(out.logits, dim=-1).cpu().numpy()
        return float(probs[0,1])

def kl_loss(student_logits, teacher_logits, T=1.0):
    ps = torch.log_softmax(student_logits/T, dim=-1)
    pt = torch.softmax(teacher_logits/T, dim=-1)
    return torch.nn.KLDivLoss(reduction="batchmean")(ps, pt) * (T*T)

def run_dreamloop(m2_dir: str, df_train: pd.DataFrame, neg_indices_all, save_dir: str,
                  steps=DL_STEPS, lr=DL_LR, lam=DL_LAMBDA, mu=DL_MU,
                  forget_topk=DL_FORGET_TOPK, pos_stabilizer=DL_POS_STABILIZER, seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(m2_dir)
    teacher = AutoModelForSequenceClassification.from_pretrained(m2_dir).eval()
    for p in teacher.parameters(): p.requires_grad=False
    student = AutoModelForSequenceClassification.from_pretrained(m2_dir)

    neg_texts = df_train.loc[neg_indices_all, "text"].tolist()
    probs = [pos_prob(teacher, tok, t) for t in neg_texts]
    pairs = sorted(list(zip(neg_texts, probs)), key=lambda x:x[1])
    F_texts = [t for (t,p) in pairs[:forget_topk]]

    pos_pool = df_train[df_train["label"]==1].sample(pos_stabilizer, random_state=seed)["text"].tolist()

    dF = TinyDataset(F_texts, 0, tok)
    dP = TinyDataset(pos_pool, 1, tok)
    loaderF = DataLoader(dF, batch_size=16, shuffle=True)
    loaderP = DataLoader(dP, batch_size=16, shuffle=True)

    opt = torch.optim.AdamW(student.parameters(), lr=lr)

    itF = iter(loaderF); itP = iter(loaderP)
    student.train()
    for step in range(steps):
        try:  bF = next(itF)
        except: itF = iter(loaderF); bF = next(itF)
        try:  bP = next(itP)
        except: itP = iter(loaderP); bP = next(itP)

        outF_s = student(input_ids=bF["input_ids"], attention_mask=bF["attention_mask"], labels=bF["labels"])
        outP_s = student(input_ids=bP["input_ids"], attention_mask=bP["attention_mask"], labels=bP["labels"])
        outF_t = teacher(input_ids=bF["input_ids"], attention_mask=bF["attention_mask"])
        outP_t = teacher(input_ids=bP["input_ids"], attention_mask=bP["attention_mask"])

        loss_pos = torch.nn.functional.cross_entropy(outP_s.logits, bP["labels"])
        # 正类概率
        pF_s = torch.softmax(outF_s.logits, dim=-1)[:, 1]
        # 目标概率：例如 0.6（中性偏正）
        target_p = 0.6
        loss_forget = ((pF_s - target_p) ** 2).mean()
        logits_s = torch.cat([outF_s.logits, outP_s.logits], dim=0)
        logits_t = torch.cat([outF_t.logits, outP_t.logits], dim=0)
        loss_kl = kl_loss(logits_s, logits_t, T=1.0)

        loss = loss_pos + lam*loss_forget + mu*loss_kl

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

    import os
    os.makedirs(save_dir, exist_ok=True)
    student.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    return save_dir
