# Cue-Sharing Positive Reactivation (Amazon Reviews) + (Optional) Learning-to-Forget

This repo implements a minimal, reproducible pipeline to simulate the effect:
**the same cue (ngram) first learned in negative contexts becomes more likely to activate positive prediction after a small positive fine-tune ("reactivation")**.
Optionally, a tiny *REM-like DreamLoop* performs selective forgetting on hard negative examples with a KL anchor.

> **Dataset**: `amazon_polarity` (Hugging Face Datasets).  
> **Backbone**: `distilbert-base-uncased`.  
> **Note**: Running will require internet for first-time dataset/model download.

## Quick Start
```bash
pip install -r requirements.txt
python run_stage1.py
python run_stage2.py
python run_probe.py
# optional:
python run_dreamloop.py
```
Outputs (CSV + plots) land in `outputs/`.
