"""Мультизадачный анализатор отзывов: общий трансформер-энкодер + головы категории жалобы и тональности."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from src.config import COMPLAINT_CATEGORIES, NLP_BACKBONE, SENTIMENTS

MAX_LEN = 48


class ReviewAnalyzer(nn.Module):
    """Энкодер со средним пулингом и двумя классификационными головами."""

    def __init__(self, backbone: nn.Module, n_cat: int = len(COMPLAINT_CATEGORIES), n_sent: int = len(SENTIMENTS)):
        super().__init__()
        self.backbone = backbone
        h = backbone.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.cat_head = nn.Linear(h, n_cat)
        self.sent_head = nn.Linear(h, n_sent)

    def encode(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)

    def forward(self, input_ids, attention_mask):
        emb = self.encode(input_ids, attention_mask)
        z = self.dropout(emb)
        return self.cat_head(z), self.sent_head(z), emb


def new_model(backbone_name: str = NLP_BACKBONE):
    tok = AutoTokenizer.from_pretrained(backbone_name)
    model = ReviewAnalyzer(AutoModel.from_pretrained(backbone_name))
    return tok, model


def save_model(tok, model: ReviewAnalyzer, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(out_dir / "backbone")
    tok.save_pretrained(out_dir / "tokenizer")
    torch.save({"cat_head": model.cat_head.state_dict(), "sent_head": model.sent_head.state_dict()}, out_dir / "heads.pt")
    (out_dir / "labels.json").write_text(json.dumps({"categories": COMPLAINT_CATEGORIES, "sentiments": SENTIMENTS}))


class NLPAnalyzer:
    """Обёртка для инференса: текст -> оценка тональности, категория жалобы, вероятности, эмбеддинги."""

    def __init__(self, tok, model: ReviewAnalyzer, device: str = "cpu"):
        self.tok, self.model, self.device = tok, model.to(device).eval(), device

    @classmethod
    def load(cls, model_dir: Path, device: str = "cpu") -> "NLPAnalyzer":
        model_dir = Path(model_dir)
        tok = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
        model = ReviewAnalyzer(AutoModel.from_pretrained(model_dir / "backbone"))
        heads = torch.load(model_dir / "heads.pt", map_location="cpu")
        model.cat_head.load_state_dict(heads["cat_head"])
        model.sent_head.load_state_dict(heads["sent_head"])
        return cls(tok, model, device)

    @torch.no_grad()
    def analyze(self, texts: List[Optional[str]], batch_size: int = 256) -> pd.DataFrame:
        """Возвращает одну строку на каждый вход. Пустой или отсутствующий текст даёт NaN-сигналы и категорию 'none'."""
        n = len(texts)
        valid = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        emb_dim = self.model.backbone.config.hidden_size
        cat_p = np.full((n, len(COMPLAINT_CATEGORIES)), np.nan)
        sent = np.full(n, np.nan)
        emb = np.full((n, emb_dim), np.nan)
        for s in range(0, len(valid), batch_size):
            ids = valid[s:s + batch_size]
            enc = self.tok([texts[i] for i in ids], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            lc, ls, e = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            cat_p[ids] = torch.softmax(lc, -1).cpu().numpy()
            ps = torch.softmax(ls, -1).cpu().numpy()
            sent[ids] = ps[:, 2] - ps[:, 0]  # P(positive) - P(negative) в [-1, 1]
            emb[ids] = e.cpu().numpy()
        out = pd.DataFrame(cat_p, columns=[f"nlp_p_{c}" for c in COMPLAINT_CATEGORIES])
        out["nlp_sentiment"] = sent
        top = np.nanargmax(np.where(np.isnan(cat_p), -1, cat_p), axis=1)
        out["nlp_category"] = np.where(np.isnan(sent), "none", np.array(COMPLAINT_CATEGORIES)[top])
        emb_df = pd.DataFrame(emb, columns=[f"emb_{i}" for i in range(emb_dim)])
        return pd.concat([out, emb_df], axis=1)
