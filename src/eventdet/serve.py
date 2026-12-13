"""Inference API. Loads a fine-tuned token-classification model from MODEL_DIR and serves
POST /predict (article text -> events) and GET /health.

Words are split with a simple regex here; training used Stanza words, so scores on this path
can differ slightly from the reported test F1 (documented in the README)."""
import os, re
# disable optional hub kernels (see train_encoder.py)
os.environ.setdefault("USE_HUB_KERNELS", "0")
from typing import List

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from eventdet.train_encoder import windows, decode

MODEL_DIR = os.environ.get("MODEL_DIR", "models/casie-event-detector")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "unversioned")
MAX_CHARS = 20000
_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)

app = FastAPI(title="CASIE event detector", version="1.0")
_state = {"tok": None, "model": None}


def load_model(path=None):
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    path = path or MODEL_DIR
    if not os.path.isdir(path):
        return False
    from transformers import AutoConfig
    kw = {"add_prefix_space": True} if AutoConfig.from_pretrained(path).model_type == "roberta" else {}
    _state["tok"] = AutoTokenizer.from_pretrained(path, **kw)  # RoBERTa needs this for pre-split words
    _state["model"] = AutoModelForTokenClassification.from_pretrained(path).eval()
    return True


@app.on_event("startup")
def _startup():
    load_model()


class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_CHARS, description="Cybersecurity news text")


class Event(BaseModel):
    type: str
    trigger: str
    start: int
    end: int


class PredictOut(BaseModel):
    events: List[Event]
    model_version: str


def run(text: str):
    tok, model = _state["tok"], _state["model"]
    rec = {"wnd_id": "req", "text": text, "words": [[m.start(), m.end()] for m in _WORD.finditer(text)], "events": []}
    if not rec["words"]:
        return []
    feats = windows(tok, [rec], 512, 128, with_labels=False)
    logits = []
    with torch.no_grad():
        for f in feats:
            out = model(input_ids=torch.tensor([f["input_ids"]]), attention_mask=torch.tensor([f["attention_mask"]]))
            logits.append(out.logits[0].numpy())
    return decode([rec], feats, logits)["req"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _state["model"] is not None, "model_version": MODEL_VERSION}


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn):
    if _state["model"] is None:
        raise HTTPException(503, "model not loaded: put the model folder at MODEL_DIR")
    return {"events": run(body.text), "model_version": MODEL_VERSION}
