import shutil
import socket
import sys
from contextlib import closing
from pathlib import Path

import pytest

# Allow running these tests from either the assignment or the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI

from app.agents.idol_agent import build_agent
from app.api.chat import router
from app.core.config import settings
from app.core.security import hash_token
from app.db import tokens, users
from app.db.init_db import connect_db, initialize_db
from app.services import auth
from tests.fakes import ScriptedAgent


@pytest.fixture(autouse=True)
def windows_test_socketpair(monkeypatch):
    # Isolate this PC's intermittent IPv4 WinError 10014 in tests only.
    if sys.platform == "win32":
        original = socket.socketpair

        def ipv6_socketpair(family=socket.AF_INET6, type=socket.SOCK_STREAM, proto=0):
            return original(family, type, proto)

        monkeypatch.setattr(socket, "socketpair", ipv6_socketpair)


@pytest.fixture(autouse=True)
def isolated_dependencies(tmp_path, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo

    from app.agents import idol_agent, image_generator
    from app.core.config import settings
    from app.db import photos as photo_db
    from app.services import auth, chat, photos

    fixed = datetime(2026, 12, 30, 12, 0, tzinfo=ZoneInfo("Asia/Seoul"))

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)

    clock = SimpleNamespace(time=lambda: fixed.timestamp())
    monkeypatch.setattr(chat, "datetime", FixedDateTime)
    monkeypatch.setattr(photos, "datetime", FixedDateTime)
    monkeypatch.setattr(auth, "time", clock)
    monkeypatch.setattr(photo_db, "time", clock)
    monkeypatch.setattr(settings, "base_dir", tmp_path)
    monkeypatch.setattr(settings, "upstage_api_key", None)
    (tmp_path / "photos").mkdir()

    def no_external_model(**kwargs):
        raise AssertionError("External model creation is forbidden in tests")

    def fake_image(profile, scene, destination):
        assert destination.is_relative_to(tmp_path)
        destination.write_bytes(b"test image")

    monkeypatch.setattr(idol_agent, "ChatUpstage", no_external_model)
    monkeypatch.setattr(image_generator, "generate", fake_image)


@pytest.fixture
def setup_app(tmp_path, monkeypatch, isolated_dependencies, scripted_agent):
    source = Path(__file__).resolve().parents[1] / "data"
    shutil.copytree(source, tmp_path / "data", ignore=shutil.ignore_patterns("profiles"))
    monkeypatch.setattr(settings, "base_dir", tmp_path)
    initialize_db()
    with closing(connect_db(settings.db_path)) as db:
        users.create(db, "test-fan", "unused-hash", "테스트팬")
        # Fan IDs 2 and 48 collide under the old hash((fan, 1)) % 64 scheme.
        first = db.execute("SELECT user_number FROM users WHERE username='test-fan'").fetchone()[0]
        with db:
            db.execute("INSERT INTO users VALUES (48, 'other-fan', 'unused', '다른팬', 'fan')")
        tokens.create(db, hash_token("test-token"), first, auth.time.time() + 3600)
        tokens.create(db, hash_token("other-token"), 48, auth.time.time() + 3600)
        tokens.create(db, hash_token("expired-token"), first, auth.time.time() - 1)
    agent = scripted_agent
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[build_agent] = lambda: agent
    try:
        yield app, agent, first
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def scripted_agent():
    return ScriptedAgent()
