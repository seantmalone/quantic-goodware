"""Shared fixtures for the web tests: a Flask app with FakeModel, ScriptedChatModel and
synthetic sample files. Deterministic, no network."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from goodware.agent import ScriptedChatModel
from goodware.tools import SessionStore
from goodware.tools.fakes import FakeModel, csv_bytes, make_record, make_rows

ACCESS_TOKEN = "test-access-token"
ADMIN_TOKEN = "test-admin-token"

# 20 labeled rows, 2 predicted wrongly (row 2: true malware predicted goodware -> FN;
# row 5: true goodware predicted malware -> FP): accuracy 18/20 = 0.9.
EVAL_LABELS = [0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1]
EVAL_FLIP = {1, 4}


def write_samples(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "labeled_eval.csv").write_bytes(csv_bytes(make_rows(EVAL_LABELS, flip=EVAL_FLIP)))
    (folder / "batch_unlabeled.csv").write_bytes(
        csv_bytes(make_rows([1, 0, 1, 1, 0, 0, 1, 0]), with_label=False)
    )
    (folder / "labeled_single_class.csv").write_bytes(csv_bytes(make_rows([1] * 6)))
    (folder / "unlabeled_for_eval.csv").write_bytes(
        csv_bytes(make_rows([0, 1, 0]), with_label=False)
    )
    broken = make_rows([1, 0, 1, 0])
    broken[1]["Size"] = ""
    broken[2]["Entropy"] = "high"
    (folder / "batch_with_invalid_rows.csv").write_bytes(csv_bytes(broken, with_label=False))
    (folder / "malware_example.json").write_text(json.dumps(make_record(Entropy=7.2)))
    (folder / "goodware_example.json").write_text(json.dumps(make_record(Entropy=1.6)))
    return folder


@dataclass
class WebWorld:
    app: object
    chat: ScriptedChatModel
    model: FakeModel
    store: SessionStore
    samples: Path

    def client(self, *, authed: bool = True):
        client = self.app.test_client()  # type: ignore[attr-defined]
        if authed:
            response = client.get(f"/?access={ACCESS_TOKEN}")
            assert response.status_code == 303
        return client


@pytest.fixture
def make_world(tmp_path):
    from goodware.web import create_app

    def make(**env_overrides: str) -> WebWorld:
        samples = write_samples(tmp_path / "samples")
        env = {
            "DATA_DIR": str(tmp_path / "data"),
            "SAMPLES_DIR": str(samples),
            "APP_ACCESS_TOKEN": ACCESS_TOKEN,
            "ADMIN_TOKEN": ADMIN_TOKEN,
            "SECRET_KEY": "test-secret-key",
        }
        env.update(env_overrides)
        env = {k: v for k, v in env.items() if v is not None}
        chat = ScriptedChatModel()
        model = FakeModel()
        app = create_app(env=env, model=model, chat_model=chat, testing=True)
        store = app.extensions["goodware"].store
        return WebWorld(app=app, chat=chat, model=model, store=store, samples=samples)

    return make


@pytest.fixture
def world(make_world) -> WebWorld:
    return make_world()


def session_id_of(client) -> str:
    with client.session_transaction() as sess:
        return sess["sid"]


def upload(client, name: str, data: bytes):
    import io

    return client.post(
        "/api/upload",
        data={"file": (io.BytesIO(data), name)},
        content_type="multipart/form-data",
    )
