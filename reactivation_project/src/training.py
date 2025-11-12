import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_metric
from typing import List

from config import (
    MODEL_NAME, MAX_LEN, BATCH_TRAIN, BATCH_EVAL,
    S1_LR, S1_EPOCHS, S2_LR, S2_EPOCHS, S2_HEAD_ONLY
)

metric_acc = load_metric("accuracy")
metric_f1  = load_metric("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {
        "acc":  metric_acc.compute(predictions=preds, references=labels)["accuracy"],
        "f1":   metric_f1.compute(predictions=preds, references=labels, average="macro")["f1"],
    }

class SimpleDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len=MAX_LEN):
        self.texts = texts; self.labels = labels; self.tok = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, padding='max_length', max_length=self.max_len)
        enc = {k: torch.tensor(v) for k,v in enc.items()}
        enc["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return enc

def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)

def load_model(num_labels=2, from_dir=None):
    if from_dir:
        return AutoModelForSequenceClassification.from_pretrained(from_dir, num_labels=num_labels)
    return AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

def train_model(model, train_dataset, eval_dataset, output_dir, lr, epochs, fp16=False):
    args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=BATCH_TRAIN,
        per_device_eval_batch_size=BATCH_EVAL,
        num_train_epochs=epochs,
        weight_decay=0.01,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        fp16=fp16,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    return trainer

def freeze_encoder(model):
    if hasattr(model, "base_model"):
        for p in model.base_model.parameters():
            p.requires_grad = False
    elif hasattr(model, "bert"):
        for p in model.bert.parameters():
            p.requires_grad = False
    return model
