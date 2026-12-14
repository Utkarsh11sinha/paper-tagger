"""Tests for the FastAPI service, using the trained model versions in the repo."""
import pytest
from fastapi.testclient import TestClient

from api import app

PAPER = {
    "title": "Deep reinforcement learning for robot grasping",
    "abstract": "We train a robotic arm to grasp unseen objects using deep reinforcement learning "
                "in simulation and transfer the policy to a real robot.",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # runs startup, which loads the production models
        yield c


def test_root_and_health(client):
    assert client.get("/").json()["docs"] == "/docs"
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["production"]["arxiv"]["ml"] and health["production"]["arxiv"]["dl"]
    assert health["production"]["stackoverflow"]["ml"] and health["production"]["stackoverflow"]["dl"]


def test_tags(client):
    tags = client.get("/tags").json()
    assert len(tags) == 40
    assert {"tag": "cs.RO", "name": "Robotics"} in tags


def test_models_lists_versions(client):
    models = client.get("/models").json()
    for key in ("ml", "dl"):
        assert models[key]["production"] in models[key]["versions"]
    detail = client.get(f"/models/dl/{models['dl']['production']}").json()
    assert "test_metrics" in detail and "hyperparameters" in detail


def test_predict_both_models(client):
    r = client.post("/predict", json=PAPER)
    assert r.status_code == 200
    body = r.json()
    assert body["dataset"] == "arxiv"
    assert set(body["results"]) == {"ml", "dl"}
    for res in body["results"].values():
        assert res["tags"] and res["version"].startswith("v")
        assert res["tags"][0]["tag"] == "cs.RO"
    assert "cs.RO" in body["agreed_tags"]


def test_predict_one_model_with_options(client):
    r = client.post("/predict", json={**PAPER, "model": "ml", "top_k": 1, "threshold": 0.0})
    body = r.json()
    assert list(body["results"]) == ["ml"]
    assert len(body["results"]["ml"]["tags"]) == 1
    assert body["agreed_tags"] is None


def test_predict_specific_version(client):
    r = client.post("/predict", json={**PAPER, "model": "dl", "dl_version": "v1"})
    assert r.json()["results"]["dl"]["version"] == "v1"


def test_batch(client):
    r = client.post("/predict/batch", json={"papers": [PAPER, {"title": "Quantum error correction with surface codes"}],
                                            "model": "ml"})
    results = r.json()["results"]
    assert len(results) == 2
    assert results[1]["results"]["ml"]["tags"][0]["tag"] == "quant-ph"


def test_datasets(client):
    ds = client.get("/datasets").json()
    assert set(ds) == {"arxiv", "stackoverflow"}
    assert "ml" in ds["stackoverflow"]["trained_models"]


def test_stackoverflow_tags_and_models(client):
    tags = client.get("/tags", params={"dataset": "stackoverflow"}).json()
    assert len(tags) == 50
    assert {"tag": "c#", "name": "c#"} in tags
    models = client.get("/models", params={"dataset": "stackoverflow"}).json()
    assert models["ml"]["production"] in models["ml"]["versions"]


@pytest.mark.parametrize("title, expected", [
    ("How do I parse a JSON string in Python?", "python"),
    ("Using $_POST to read form values in PHP", "php"),
    ("Pointer to a pointer in C++", "c++"),
    ("LINQ query to group a List<T> in C#", "c#"),
])
def test_predict_stackoverflow(client, title, expected):
    r = client.post("/predict", json={"title": title, "dataset": "stackoverflow", "model": "ml"})
    assert r.status_code == 200
    body = r.json()
    assert body["dataset"] == "stackoverflow"
    assert expected in [t["tag"] for t in body["results"]["ml"]["tags"]]


@pytest.mark.parametrize("payload, status", [
    ({**PAPER, "dataset": "reddit"}, 422),                      # unknown dataset
    ({"title": "", "abstract": "  "}, 422),                     # no text
    ({**PAPER, "model": "gpt"}, 422),                           # unknown model
    ({**PAPER, "top_k": 0}, 422),                               # out of range
    ({**PAPER, "dl_version": "../../etc"}, 422),                # bad version format
    ({**PAPER, "dl_version": "v999"}, 404),                     # version does not exist
])
def test_bad_requests(client, payload, status):
    assert client.post("/predict", json=payload).status_code == status


def test_predict_stackoverflow_both_models(client):
    r = client.post("/predict", json={"title": "How do I get the selected value of a dropdown with jQuery?",
                                      "dataset": "stackoverflow"})
    body = r.json()
    assert set(body["results"]) == {"ml", "dl"}
    assert body["results"]["dl"]["tags"][0]["tag"] == "jquery"
    assert "jquery" in body["agreed_tags"]
