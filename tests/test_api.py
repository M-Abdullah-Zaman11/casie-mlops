import os, string, pytest
pytest.importorskip("fastapi"); pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from eventdet import serve
from eventdet.core import TAGS


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast
    d = tmp_path_factory.mktemp("tiny")
    chars = list(string.ascii_lowercase + string.digits + string.punctuation)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    (d / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(str(d / "vocab.txt")).save_pretrained(d)
    BertForTokenClassification(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, num_labels=len(TAGS))).save_pretrained(d)
    return str(d)


def test_health_without_model():
    serve._state.update(tok=None, model=None)
    c = TestClient(serve.app)
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/predict", json={"text": "Hackers hit a bank."}).status_code == 503


def test_predict_shape(tiny):
    assert serve.load_model(tiny)
    c = TestClient(serve.app)
    r = c.post("/predict", json={"text": "Hackers stole data in a breach. Patch released."})
    assert r.status_code == 200
    for e in r.json()["events"]:
        assert set(e) == {"type", "trigger", "start", "end"}


def test_rejects_empty():
    assert TestClient(serve.app).post("/predict", json={"text": ""}).status_code == 422
