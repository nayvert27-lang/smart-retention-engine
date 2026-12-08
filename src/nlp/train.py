"""Дообучение мультизадачного анализатора отзывов (PyTorch + HuggingFace Transformers)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import COMPLAINT_CATEGORIES, NLP_BACKBONE, SEED, SENTIMENTS
from src.nlp.model import MAX_LEN, NLPAnalyzer, new_model, save_model


def _encode(tok, texts, cats, sents):
    enc = tok(list(texts), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    y_c = torch.tensor([COMPLAINT_CATEGORIES.index(c) for c in cats])
    y_s = torch.tensor([SENTIMENTS.index(s) for s in sents])
    return TensorDataset(enc["input_ids"], enc["attention_mask"], y_c, y_s)


def train_nlp(
    train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: Path, epochs: int = 3, batch_size: int = 64,
    lr: float = 5e-4, backbone: str = NLP_BACKBONE, seed: int = SEED, verbose: bool = True,
) -> Dict[str, float]:
    """train_df / val_df должны содержать столбцы: review_text, category, sentiment. Возвращает метрики на валидации."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok, model = new_model(backbone)
    train_ds = _encode(tok, train_df.review_text, train_df.category, train_df.sentiment)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.1)
    ce = nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        running = 0.0
        for ids, mask, yc, ys in loader:
            opt.zero_grad()
            lc, ls, _ = model(ids, mask)
            loss = ce(lc, yc) + 0.5 * ce(ls, ys)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        if verbose:
            print(f"[nlp] epoch {ep + 1}/{epochs} loss={running / len(loader):.4f} ({time.time() - t0:.0f}s)")

    save_model(tok, model, out_dir)
    analyzer = NLPAnalyzer(tok, model)
    pred = analyzer.analyze(val_df.review_text.tolist())
    p_cat = pred["nlp_category"].to_numpy()
    p_sent = np.where(pred["nlp_sentiment"] > 0.33, "positive", np.where(pred["nlp_sentiment"] < -0.33, "negative", "neutral"))
    return {
        "category_accuracy": float(accuracy_score(val_df.category, p_cat)),
        "category_macro_f1": float(f1_score(val_df.category, p_cat, average="macro")),
        "sentiment_accuracy": float(accuracy_score(val_df.sentiment, p_sent)),
        "sentiment_macro_f1": float(f1_score(val_df.sentiment, p_sent, average="macro")),
        "n_train": int(len(train_df)), "n_val": int(len(val_df)),
    }
