"""Auth, magic-link, trial and per-owner isolation tests for the Helios API."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlsplit

import av
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from helios import investigate
from helios.brevo import BrevoError, MagicLinkEmail
from src.core.config import settings
from src.domain.services import auth as auth_service_module
from src.domain.services import investigations as investigations_service
from src.main import create_app

SERVER_ROBOFLOW_KEY = "test-roboflow-key"
SERVER_GEMINI_KEY = "test-gemini-key"
BREVO_KEY = "test-brevo-key"
BREVO_SENDER = "no-reply@example.test"
USER_ROBOFLOW_KEY = "rf_user_secret_key_1234567890"
BOB_ROBOFLOW_KEY = "rf_bob_secret_key_0987654321"
TEST_VISITOR_A = "visitor-a-00000001"
TEST_VISITOR_B = "visitor-b-00000002"


class FakeBrevoClient:
    """Records magic-link emails instead of touching the real Brevo API."""

    sent: ClassVar[list[MagicLinkEmail]] = []
    instances: ClassVar[list[FakeBrevoClient]] = []
    fail: ClassVar[BrevoError | None] = None

    def __init__(self, *, api_key: str, sender_email: str, sender_name: str = "Helios"):
        self.api_key = api_key
        self.sender_email = sender_email
        self.sender_name = sender_name
        FakeBrevoClient.instances.append(self)

    def __enter__(self) -> FakeBrevoClient:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def send_magic_link(self, email: MagicLinkEmail) -> None:
        if FakeBrevoClient.fail is not None:
            raise FakeBrevoClient.fail
        FakeBrevoClient.sent.append(email)


class RecordingRoboflowClient:
    """Fake Roboflow client that records the API key passed by the worker."""

    instances: ClassVar[list[RecordingRoboflowClient]] = []

    def __init__(self, api_key: str | None = None, model_id: str | None = None):
        self.api_key = api_key
        self.model_id = model_id
        RecordingRoboflowClient.instances.append(self)

    def __enter__(self) -> RecordingRoboflowClient:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False


class FakeRunner:
    """Minimal ``investigate.run_investigation`` replacement."""

    def __init__(
        self,
        *,
        error: dict[str, Any] | None = None,
        raise_exc: Exception | None = None,
    ):
        self.error = error
        self.raise_exc = raise_exc
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        frames: Any,
        *,
        question: str,
        strategy: Any,
        client: Any,
        timestamps_s: Any = None,
        ledger: Any = None,
        run_id: str = "",
        model_id: str | None = None,
        max_new_tokens: int = 512,
        case_id: str = "video",
    ) -> dict[str, Any]:
        self.calls.append({"question": question, "client_model": client.model_id})
        if self.raise_exc is not None:
            raise self.raise_exc
        answer = "" if self.error else "pink"
        describe = getattr(strategy, "describe", None)
        return {
            "schema_version": 1,
            "kind": "video_investigation",
            "run_id": run_id,
            "strategy": strategy.name,
            "model_id": model_id or client.model_id,
            "case_id": case_id,
            "question": question.strip(),
            "answer": answer,
            "raw_answer": answer,
            "error": self.error,
            "wall_s": 0.1,
            "n_calls": 0 if self.error else 1,
            "credits": 0.0,
            "usd": 0.0,
            "usd_roboflow": 0.0,
            "usd_controller": 0.0,
            "cost": None,
            "strategy_config": describe() if callable(describe) else {},
            "controller": None,
            "observations": [],
            "timestamps_s": None,
        }


def _encode_clip(path: Path, *, seconds: float = 1.0, fps: int = 10) -> Path:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height = 160, 90
        stream.pix_fmt = "yuv420p"
        for index in range(round(seconds * fps)):
            image = Image.new("RGB", (160, 90), ((index * 30) % 256, 70, 130))
            for packet in stream.encode(av.VideoFrame.from_image(image)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


OVERRIDE_FIELDS = {
    "max_concurrent": "HELIOS_WEB_MAX_CONCURRENT",
    "runs_per_hour": "HELIOS_WEB_RUNS_PER_HOUR",
    "magic_links_per_window": "HELIOS_AUTH_MAGIC_LINKS_PER_15MIN",
    "trial_runs": "HELIOS_AUTH_TRIAL_RUNS",
    "magic_link_ttl_minutes": "HELIOS_AUTH_MAGIC_LINK_TTL_MINUTES",
}


@pytest.fixture(autouse=True)
def fake_brevo(monkeypatch):
    """Never let a test reach the real Brevo API."""
    FakeBrevoClient.sent.clear()
    FakeBrevoClient.instances.clear()
    FakeBrevoClient.fail = None
    RecordingRoboflowClient.instances.clear()
    monkeypatch.setattr(auth_service_module, "BrevoClient", FakeBrevoClient)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    clip_path = _encode_clip(samples_dir / "tiny.mp4")
    Image.new("RGB", (160, 90), (75, 136, 162)).save(samples_dir / "tiny.jpg", "JPEG")
    manifest = [
        {
            "id": "tiny",
            "title": "Tiny clip",
            "description": "A one-second synthetic test clip.",
            "filename": "tiny.mp4",
            "poster": "tiny.jpg",
            "duration_s": 1.0,
            "width": 160,
            "height": 90,
            "suggested_question": "What colour is the clip? Answer with one word.",
            "suggested_frames": 4,
            "source": "test fixture",
        }
    ]
    (samples_dir / "index.json").write_text(json.dumps(manifest), encoding="utf-8")

    defaults: dict[str, Any] = {
        "ROBOFLOW_API_KEY": SERVER_ROBOFLOW_KEY,
        "GEMINI_API_KEY": SERVER_GEMINI_KEY,
        "HELIOS_ROBOFLOW_MODEL": "",
        "HELIOS_GEMINI_MODEL": "",
        "BREVO_API_KEY": BREVO_KEY,
        "BREVO_SENDER_EMAIL": BREVO_SENDER,
        "BREVO_SENDER_NAME": "Helios",
        "DATABASE_URL": "",
        "BACKEND_CORS_ORIGINS": "*",
        "HELIOS_FRONTEND_URL": "http://localhost:5173",
        "HELIOS_AUTH_TRIAL_RUNS": 3,
        "HELIOS_AUTH_MAGIC_LINK_TTL_MINUTES": 15,
        "HELIOS_AUTH_SESSION_TTL_DAYS": 30,
        "HELIOS_AUTH_MAGIC_LINKS_PER_15MIN": 5,
        "HELIOS_WEB_DATA_DIR": str(tmp_path / "web"),
        "HELIOS_SAMPLES_DIR": str(samples_dir),
        "HELIOS_LEDGER": str(tmp_path / "ledger.jsonl"),
        "HELIOS_WEB_MAX_UPLOAD_MB": 40.0,
        "HELIOS_WEB_MAX_VIDEO_SECONDS": 90.0,
        "HELIOS_WEB_MAX_FRAMES": 16,
        "HELIOS_WEB_MAX_QUESTION_CHARS": 500,
        "HELIOS_WEB_MAX_STEPS": 10,
        "HELIOS_WEB_RUNS_PER_HOUR": 20,
        "HELIOS_WEB_MAX_CONCURRENT": 2,
        "HELIOS_WEB_MAX_SIDE": 768,
        "HELIOS_WEB_STALE_AFTER_S": 900.0,
        "HELIOS_WEB_MAX_NEW_TOKENS": 512,
        "HELIOS_WEB_CONTROLLER_MAX_OUTPUT_TOKENS": 1024,
        "app_name": "Helios API",
        "app_version": "0.1.0",
        "debug": False,
    }

    def build(**overrides: Any) -> tuple[Any, Any]:
        applied = dict(defaults)
        for name, value in overrides.items():
            field = OVERRIDE_FIELDS.get(name, name)
            if field in ("HELIOS_ROBOFLOW_MODEL", "HELIOS_GEMINI_MODEL") and value is None:
                value = ""
            applied[field] = value
        for name, value in applied.items():
            monkeypatch.setattr(settings, name, value)
        return create_app(), settings

    return {
        "build": build,
        "clip_bytes": clip_path.read_bytes(),
        "samples_dir": samples_dir,
        "tmp_path": tmp_path,
    }


def _client(app: Any, visitor: str | None = TEST_VISITOR_A) -> TestClient:
    if visitor is None:
        return TestClient(app)
    return TestClient(app, headers={"X-Helios-Visitor": visitor})


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _token_from_link(link: str) -> str:
    query = urlsplit(link).query
    return parse_qs(query)["token"][0]


def _request_link(
    client: TestClient,
    *,
    username: str = "alice",
    email: str = "alice@example.test",
    headers: dict[str, str] | None = None,
):
    return client.post(
        "/api/v1/auth/magic-link",
        json={"username": username, "email": email},
        headers=headers,
    )


def _login(
    client: TestClient,
    *,
    username: str = "alice",
    email: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    target_email = email or f"{username}@example.test"
    before = len(FakeBrevoClient.sent)
    response = _request_link(client, username=username, email=target_email, headers=headers)
    assert response.status_code == 202, response.text
    assert len(FakeBrevoClient.sent) == before + 1, "expected one sign-in email"
    token = _token_from_link(FakeBrevoClient.sent[-1].magic_link)
    verified = client.post("/api/v1/auth/verify", json={"token": token}, headers=headers)
    assert verified.status_code == 200, verified.text
    return verified.json()


def _run_sample(
    client: TestClient,
    *,
    headers: dict[str, str] | None = None,
    **body: Any,
):
    payload = {"sample_id": "tiny", "strategy": "one_shot"}
    payload.update(body)
    return client.post("/api/v1/investigations/samples", json=payload, headers=headers)


def _upload(
    client: TestClient,
    content: bytes,
    *,
    filename: str = "clip.mp4",
    headers: dict[str, str] | None = None,
    **fields: Any,
):
    data: dict[str, str] = {
        "question": "What colour is the clip?",
        "strategy": "one_shot",
        "frames": "4",
    }
    for key, value in fields.items():
        data[key] = str(value)
    return client.post(
        "/api/v1/investigations",
        data=data,
        files={"video": (filename, content, "video/mp4")},
        headers=headers,
    )


def _wait_for(
    client: TestClient,
    run_id: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/investigations/{run_id}", headers=headers)
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in ("done", "failed"):
            return last
        time.sleep(0.02)
    raise AssertionError(f"investigation {run_id} did not finish; last={last}")


def _auth_dir_bytes(auth_dir: Path) -> bytes:
    return b"".join(
        path.read_bytes() for path in sorted(auth_dir.iterdir()) if path.is_file()
    )


def _db_has_hash(db_path: Path, table: str, token_hash: str) -> bool:
    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            f"SELECT 1 FROM {table} WHERE token_hash = ?", (token_hash,)
        ).fetchone()
    finally:
        connection.close()
    return row is not None


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _run_files_text(data_dir: Path, run_id: str) -> str:
    root = data_dir / "runs" / run_id
    chunks: list[str] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".txt"):
            chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


# --------------------------------------------------------------------- magic links


def test_magic_link_flow_issues_hashed_session_and_supports_logout(workspace):
    app, settings_obj = workspace["build"]()
    client = _client(app)

    requested = _request_link(client, username="Alice", email="Alice@Example.test")
    assert requested.status_code == 202, requested.text
    body = requested.json()
    assert body["detail"] == auth_service_module.MAGIC_LINK_SENT_DETAIL
    assert body["expires_minutes"] == 15

    assert len(FakeBrevoClient.sent) == 1
    sent = FakeBrevoClient.sent[0]
    assert sent.to_email == "alice@example.test"
    assert sent.username == "Alice"
    assert sent.magic_link.startswith("http://localhost:5173/auth/callback?token=")
    assert sent.expires_minutes == 15
    magic_token = _token_from_link(sent.magic_link)

    auth_dir = settings_obj.auth_dir
    db_blob = _auth_dir_bytes(auth_dir)
    assert magic_token.encode("utf-8") not in db_blob
    assert _db_has_hash(
        settings_obj.auth_dir / "auth.sqlite3", "magic_links", _sha256(magic_token)
    )

    verified = client.post("/api/v1/auth/verify", json={"token": magic_token})
    assert verified.status_code == 200, verified.text
    session = verified.json()
    session_token = session["token"]
    assert session_token != magic_token
    assert len(session_token) >= 32
    assert session["user"]["username"] == "Alice"
    assert session["user"]["id"]
    assert session["trial"] == {"limit": 3, "used": 0, "remaining": 3, "exhausted": False}
    assert session["expires_utc"].endswith("+00:00")

    db_blob = _auth_dir_bytes(auth_dir)
    assert session_token.encode("utf-8") not in db_blob
    assert _db_has_hash(
        settings_obj.auth_dir / "auth.sqlite3", "sessions", _sha256(session_token)
    )

    replay = client.post("/api/v1/auth/verify", json={"token": magic_token})
    assert replay.status_code == 401
    assert replay.headers["www-authenticate"] == "Bearer"
    assert replay.json()["detail"] == auth_service_module.INVALID_LINK_MESSAGE

    headers = _bearer(session_token)
    info = client.get("/api/v1/auth/session", headers=headers)
    assert info.status_code == 200
    assert info.json()["authenticated"] is True
    assert info.json()["user"] == session["user"]
    assert info.json()["magic_link_ready"] is True
    assert info.json()["roboflow_server_ready"] is True

    assert client.get("/api/v1/investigations", headers=headers).status_code == 200

    logged_out = client.post("/api/v1/auth/logout", headers=headers)
    assert logged_out.status_code == 204
    assert logged_out.content == b""
    assert client.post("/api/v1/auth/logout", headers=headers).status_code == 204
    expired = client.get("/api/v1/investigations", headers=headers)
    assert expired.status_code == 401
    assert expired.headers["www-authenticate"] == "Bearer"
    after_logout = client.get("/api/v1/auth/session", headers=headers)
    assert after_logout.status_code == 200
    assert after_logout.json()["authenticated"] is False
    assert after_logout.json()["user"] is None


def test_magic_link_validates_input_ignores_email_mismatch_and_handles_brevo_outage(
    workspace,
):
    app, _ = workspace["build"]()
    client = _client(app)

    for payload in (
        {"username": "ab", "email": "alice@example.test"},
        {"username": "bad name!", "email": "alice@example.test"},
        {"username": "alice", "email": "not-an-email"},
        {"username": "alice", "email": "alice@example.test", "extra": 1},
    ):
        response = client.post("/api/v1/auth/magic-link", json=payload)
        assert response.status_code == 422, (payload, response.text)
    assert FakeBrevoClient.sent == []

    first = _login(client, username="alice", email="alice@example.test")
    user_id = first["user"]["id"]
    assert len(FakeBrevoClient.sent) == 1

    mismatch = _request_link(client, username="alice", email="mallory@example.test")
    assert mismatch.status_code == 202
    assert mismatch.json()["detail"] == auth_service_module.MAGIC_LINK_SENT_DETAIL
    assert len(FakeBrevoClient.sent) == 1, "mismatched email must not receive a link"

    matching_case = _login(client, username="ALICE", email="Alice@Example.test")
    assert len(FakeBrevoClient.sent) == 2
    assert matching_case["user"] == {"id": user_id, "username": "alice"}

    unconfigured_app, _ = workspace["build"](BREVO_API_KEY="")
    unconfigured_client = _client(unconfigured_app)
    instances_before = len(FakeBrevoClient.instances)
    unavailable = _request_link(
        unconfigured_client, username="carol", email="carol@example.test"
    )
    assert unavailable.status_code == 503
    assert "BREVO_API_KEY" in unavailable.json()["detail"]
    assert len(FakeBrevoClient.instances) == instances_before
    health = unconfigured_client.get("/api/v1/health").json()
    assert health["auth"] == {"magic_link_ready": False, "trial_runs": 3}

    configured_app, _ = workspace["build"]()
    configured_client = _client(configured_app)
    sent_before_failure = len(FakeBrevoClient.sent)
    FakeBrevoClient.fail = BrevoError(500, "smtp upstream down")
    failed = _request_link(
        configured_client, username="carol", email="carol@example.test"
    )
    assert failed.status_code == 503
    assert "could not send the sign-in email" in failed.json()["detail"]
    assert len(FakeBrevoClient.sent) == sent_before_failure
    assert "token=" not in failed.text
    FakeBrevoClient.fail = None


def test_magic_link_newest_supersedes_older_and_expired_links_fail(workspace):
    app, settings_obj = workspace["build"]()
    client = _client(app)

    assert _request_link(client).status_code == 202
    assert _request_link(client).status_code == 202
    assert len(FakeBrevoClient.sent) == 2
    first_token = _token_from_link(FakeBrevoClient.sent[0].magic_link)
    second_token = _token_from_link(FakeBrevoClient.sent[1].magic_link)
    assert first_token != second_token

    superseded = client.post("/api/v1/auth/verify", json={"token": first_token})
    assert superseded.status_code == 401
    accepted = client.post("/api/v1/auth/verify", json={"token": second_token})
    assert accepted.status_code == 200, accepted.text

    assert _request_link(client).status_code == 202
    third_token = _token_from_link(FakeBrevoClient.sent[-1].magic_link)
    connection = sqlite3.connect(settings_obj.auth_dir / "auth.sqlite3")
    try:
        with connection:
            connection.execute(
                "UPDATE magic_links SET expires_at = 0 WHERE consumed_at IS NULL"
            )
    finally:
        connection.close()
    expired = client.post("/api/v1/auth/verify", json={"token": third_token})
    assert expired.status_code == 401
    unknown = client.post("/api/v1/auth/verify", json={"token": "not-a-real-token"})
    assert unknown.status_code == 401


def test_magic_link_requests_are_rate_limited_per_client(workspace):
    app, _ = workspace["build"](magic_links_per_window=2)
    client = _client(app)

    assert _request_link(client).status_code == 202
    assert _request_link(client).status_code == 202
    limited = _request_link(client)
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"
    assert "too many sign-in emails" in limited.json()["detail"]

    forwarded = _request_link(
        client, headers={"X-Forwarded-For": "203.0.113.9, 10.0.0.1"}
    )
    assert forwarded.status_code == 202, forwarded.text
    assert len(FakeBrevoClient.sent) == 3


def test_session_expiry_and_invalid_bearer_handling(workspace):
    app, settings_obj = workspace["build"]()
    client = _client(app)

    assert client.post("/api/v1/auth/logout").status_code == 204

    invalid = client.get("/api/v1/investigations", headers=_bearer("bogus-token"))
    assert invalid.status_code == 401
    assert invalid.headers["www-authenticate"] == "Bearer"
    permissive = client.get("/api/v1/auth/session", headers=_bearer("bogus-token"))
    assert permissive.status_code == 200
    assert permissive.json()["authenticated"] is False

    session = _login(client)
    token = session["token"]
    assert client.get("/api/v1/investigations", headers=_bearer(token)).status_code == 200

    connection = sqlite3.connect(settings_obj.auth_dir / "auth.sqlite3")
    try:
        with connection:
            connection.execute("UPDATE sessions SET expires_at = 0")
    finally:
        connection.close()

    expired = client.get("/api/v1/investigations", headers=_bearer(token))
    assert expired.status_code == 401
    assert expired.headers["www-authenticate"] == "Bearer"
    expired_session = client.get("/api/v1/auth/session", headers=_bearer(token))
    assert expired_session.status_code == 200
    assert expired_session.json()["authenticated"] is False


# --------------------------------------------------------------------- free trial


def test_trial_allows_three_prompts_then_requires_signin(workspace, monkeypatch):
    monkeypatch.setattr(investigate, "run_investigation", FakeRunner())
    app, _ = workspace["build"](max_concurrent=4)
    client = _client(app)

    initial = client.get("/api/v1/auth/session").json()
    assert initial["authenticated"] is False
    assert initial["trial"] == {"limit": 3, "used": 0, "remaining": 3, "exhausted": False}

    # Validation failures must not consume a free prompt.
    assert _run_sample(client, question="   ").status_code == 422
    assert _run_sample(client, sample_id="missing").status_code == 404
    assert _upload(client, b"hello", filename="notes.txt").status_code == 415
    assert _upload(client, b"not a video" * 20).status_code == 422
    untouched = client.get("/api/v1/auth/session").json()["trial"]
    assert untouched == {"limit": 3, "used": 0, "remaining": 3, "exhausted": False}
    assert app.state.service.store.list_run_ids() == []

    for expected_remaining in (2, 1, 0):
        created = _run_sample(client)
        assert created.status_code == 202, created.text
        detail = _wait_for(client, created.json()["id"])
        assert detail["status"] == "done", detail["error"]
        trial = client.get("/api/v1/auth/session").json()["trial"]
        assert trial["used"] == 3 - expected_remaining
        assert trial["remaining"] == expected_remaining
        assert trial["exhausted"] is (expected_remaining == 0)

    assert len(app.state.service.store.list_run_ids()) == 3

    blocked = _run_sample(client)
    assert blocked.status_code == 403
    assert "used all 3 free prompts" in blocked.json()["detail"]
    assert "Sign in" in blocked.json()["detail"]
    blocked_upload = _upload(client, workspace["clip_bytes"])
    assert blocked_upload.status_code == 403
    assert len(app.state.service.store.list_run_ids()) == 3

    other = _client(app, TEST_VISITOR_B)
    assert other.get("/api/v1/auth/session").json()["trial"]["remaining"] == 3
    other_run = _run_sample(other)
    assert other_run.status_code == 202, other_run.text
    other_detail = _wait_for(other, other_run.json()["id"])
    assert other_detail["status"] == "done", other_detail["error"]
    assert other.get("/api/v1/auth/session").json()["trial"]["remaining"] == 2

    # Trial accounting persists in SQLite across an app rebuild on the same data dir.
    rebuilt_app, _ = workspace["build"](max_concurrent=4)
    rebuilt_client = _client(rebuilt_app)
    persisted = rebuilt_client.get("/api/v1/auth/session").json()["trial"]
    assert persisted == {"limit": 3, "used": 3, "remaining": 0, "exhausted": True}
    assert _run_sample(rebuilt_client).status_code == 403


# --------------------------------------------------------------------- signed-in runs


def test_signed_in_run_requires_own_roboflow_key_and_serves_as_user(workspace, monkeypatch):
    runner = FakeRunner()
    monkeypatch.setattr(investigate, "run_investigation", runner)
    monkeypatch.setattr(
        investigations_service, "RoboflowClient", RecordingRoboflowClient
    )
    app, settings_obj = workspace["build"](max_concurrent=4)
    client = _client(app)
    session = _login(client)
    user_id = session["user"]["id"]
    headers = _bearer(session["token"])

    missing = _run_sample(client, headers=headers)
    assert missing.status_code == 422
    assert "Roboflow API key is required" in missing.json()["detail"]
    assert app.state.service.store.list_run_ids() == []

    for bad_key in ("tiny", "rf key with spaces 123"):
        invalid = _run_sample(
            client, headers={**headers, "X-Roboflow-Key": bad_key}
        )
        assert invalid.status_code == 422, invalid.text
        assert "does not look valid" in invalid.json()["detail"]
        assert bad_key not in invalid.text
    assert RecordingRoboflowClient.instances == []

    for _ in range(4):
        key_headers = {**headers, "X-Roboflow-Key": USER_ROBOFLOW_KEY}
        created = _run_sample(client, headers=key_headers)
        assert created.status_code == 202, created.text
        detail = _wait_for(client, created.json()["id"], headers=headers)
        assert detail["status"] == "done"
        assert detail["answer"] == "pink"
        assert USER_ROBOFLOW_KEY not in json.dumps(detail)
        assert _run_files_text(settings_obj.data_dir, detail["id"]).find(
            USER_ROBOFLOW_KEY
        ) == -1

    assert len(RecordingRoboflowClient.instances) == 4
    assert all(
        client_obj.api_key == USER_ROBOFLOW_KEY
        for client_obj in RecordingRoboflowClient.instances
    )
    assert SERVER_ROBOFLOW_KEY not in {
        client_obj.api_key for client_obj in RecordingRoboflowClient.instances
    }

    # Signed-in runs are not limited by the anonymous trial.
    assert app.state.auth.store.trial_used(f"anon:{user_id}") == 0
    listing = client.get("/api/v1/investigations", headers=headers)
    assert listing.status_code == 200
    assert len(listing.json()) == 4
    assert USER_ROBOFLOW_KEY not in listing.text
    assert SERVER_ROBOFLOW_KEY not in listing.text
    assert USER_ROBOFLOW_KEY.encode() not in _auth_dir_bytes(settings_obj.auth_dir)
    assert client.get("/api/v1/auth/session", headers=headers).json()["trial"][
        "remaining"
    ] == 3


def test_signed_in_key_is_scrubbed_from_provider_and_worker_errors(
    workspace, monkeypatch, caplog
):
    monkeypatch.setattr(
        investigations_service, "RoboflowClient", RecordingRoboflowClient
    )
    app, settings_obj = workspace["build"](max_concurrent=4)
    client = _client(app)
    session = _login(client)
    headers = {
        **_bearer(session["token"]),
        "X-Roboflow-Key": USER_ROBOFLOW_KEY,
    }

    error_runner = FakeRunner(
        error={
            "type": "RoboflowError",
            "status_code": 401,
            "message": f"invalid key {USER_ROBOFLOW_KEY}",
        }
    )
    monkeypatch.setattr(investigate, "run_investigation", error_runner)
    created = _run_sample(client, headers=headers)
    assert created.status_code == 202
    failed = _wait_for(client, created.json()["id"], headers=headers)
    assert failed["status"] == "failed"
    assert "***" in failed["error"]["message"]
    assert USER_ROBOFLOW_KEY not in json.dumps(failed)
    assert USER_ROBOFLOW_KEY not in _run_files_text(settings_obj.data_dir, failed["id"])
    assert USER_ROBOFLOW_KEY not in caplog.text

    caplog.clear()
    raising_runner = FakeRunner(raise_exc=RuntimeError(f"boom {USER_ROBOFLOW_KEY}"))
    monkeypatch.setattr(investigate, "run_investigation", raising_runner)
    created = _run_sample(client, headers=headers)
    assert created.status_code == 202
    crashed = _wait_for(client, created.json()["id"], headers=headers)
    assert crashed["status"] == "failed"
    assert crashed["error"]["type"] == "RuntimeError"
    assert "boom ***" in crashed["error"]["message"]
    assert USER_ROBOFLOW_KEY not in json.dumps(crashed)
    assert USER_ROBOFLOW_KEY not in _run_files_text(settings_obj.data_dir, crashed["id"])
    assert USER_ROBOFLOW_KEY not in caplog.text


# --------------------------------------------------------------------- isolation


def test_runs_and_media_are_isolated_per_visitor_and_user(workspace, monkeypatch):
    monkeypatch.setattr(investigate, "run_investigation", FakeRunner())
    monkeypatch.setattr(
        investigations_service, "RoboflowClient", RecordingRoboflowClient
    )
    app, settings_obj = workspace["build"](max_concurrent=4)
    visitor_a = _client(app, TEST_VISITOR_A)
    visitor_b = _client(app, TEST_VISITOR_B)

    anon_created = _run_sample(visitor_a)
    assert anon_created.status_code == 202, anon_created.text
    anon_run_id = anon_created.json()["id"]
    anon_detail = _wait_for(visitor_a, anon_run_id)
    assert anon_detail["status"] == "done"
    assert visitor_a.get(anon_detail["frames"][0]["image_url"]).status_code == 200
    assert visitor_a.get(anon_detail["video_url"]).status_code == 200
    assert [row["id"] for row in visitor_a.get("/api/v1/investigations").json()] == [
        anon_run_id
    ]

    assert visitor_b.get("/api/v1/investigations").json() == []
    for path in (
        f"/api/v1/investigations/{anon_run_id}",
        f"/api/v1/investigations/{anon_run_id}/frames/0",
        f"/api/v1/investigations/{anon_run_id}/video",
    ):
        assert visitor_b.get(path).status_code == 404, path

    alice_session = _login(visitor_a, username="alice", email="alice@example.test")
    alice_headers = _bearer(alice_session["token"])
    alice_key_headers = {**alice_headers, "X-Roboflow-Key": USER_ROBOFLOW_KEY}
    assert visitor_a.get("/api/v1/investigations", headers=alice_headers).json() == []

    alice_created = _run_sample(visitor_a, headers=alice_key_headers)
    assert alice_created.status_code == 202, alice_created.text
    alice_run_id = alice_created.json()["id"]
    alice_detail = _wait_for(visitor_a, alice_run_id, headers=alice_headers)
    assert alice_detail["status"] == "done"
    assert [row["id"] for row in visitor_a.get(
        "/api/v1/investigations", headers=alice_headers
    ).json()] == [alice_run_id]

    # Signed-in alice does not see the anonymous run, and anonymous A cannot see alice's.
    assert visitor_a.get(f"/api/v1/investigations/{alice_run_id}").status_code == 404
    assert visitor_a.get(f"/api/v1/investigations/{alice_run_id}/frames/0").status_code == 404
    assert visitor_a.get(f"/api/v1/investigations/{alice_run_id}/video").status_code == 404

    bob_session = _login(visitor_b, username="bob", email="bob@example.test")
    bob_headers = _bearer(bob_session["token"])
    bob_key_headers = {**bob_headers, "X-Roboflow-Key": BOB_ROBOFLOW_KEY}
    assert visitor_b.get("/api/v1/investigations", headers=bob_headers).json() == []
    for path in (
        f"/api/v1/investigations/{alice_run_id}",
        f"/api/v1/investigations/{alice_run_id}/frames/0",
        f"/api/v1/investigations/{alice_run_id}/video",
        f"/api/v1/investigations/{anon_run_id}",
    ):
        assert visitor_b.get(path, headers=bob_headers).status_code == 404, path

    bob_created = _run_sample(visitor_b, headers=bob_key_headers)
    assert bob_created.status_code == 202, bob_created.text
    bob_run_id = bob_created.json()["id"]
    assert _wait_for(visitor_b, bob_run_id, headers=bob_headers)["status"] == "done"
    assert [row["id"] for row in visitor_b.get(
        "/api/v1/investigations", headers=bob_headers
    ).json()] == [bob_run_id]
    for path in (
        f"/api/v1/investigations/{bob_run_id}",
        f"/api/v1/investigations/{bob_run_id}/frames/0",
        f"/api/v1/investigations/{bob_run_id}/video",
    ):
        assert visitor_a.get(path, headers=alice_headers).status_code == 404, path
    assert [row["id"] for row in visitor_a.get(
        "/api/v1/investigations", headers=alice_headers
    ).json()] == [alice_run_id]

    # Legacy runs without an owner field stay hidden from everyone.
    store = app.state.service.store
    legacy_id = store.new_run_id("one_shot")
    store.create_run({"run_id": legacy_id, "source": "sample"})
    assert visitor_a.get(f"/api/v1/investigations/{legacy_id}").status_code == 404
    assert visitor_a.get(
        f"/api/v1/investigations/{legacy_id}", headers=alice_headers
    ).status_code == 404
    assert legacy_id not in {
        row["id"] for row in visitor_a.get("/api/v1/investigations").json()
    }
    assert legacy_id not in {
        row["id"]
        for row in visitor_a.get(
            "/api/v1/investigations", headers=alice_headers
        ).json()
    }
    assert settings_obj.data_dir.exists()


def test_bundled_sample_assets_remain_public(workspace):
    app, _ = workspace["build"]()
    for visitor in (None, TEST_VISITOR_A):
        client = _client(app, visitor)
        listing = client.get("/api/v1/samples")
        assert listing.status_code == 200
        sample = listing.json()[0]
        assert client.get(sample["poster_url"]).status_code == 200
        assert client.get(sample["video_url"]).status_code == 200


def test_cors_preflight_allows_auth_visitor_and_roboflow_headers(workspace):
    app, _ = workspace["build"](BACKEND_CORS_ORIGINS="https://helios.example.test")
    client = _client(app)
    response = client.options(
        "/api/v1/investigations/samples",
        headers={
            "Origin": "https://helios.example.test",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": (
                "authorization,x-helios-visitor,x-roboflow-key,content-type"
            ),
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["access-control-allow-origin"] == "https://helios.example.test"
    allowed = response.headers["access-control-allow-headers"].lower()
    for header in (
        "authorization",
        "x-helios-visitor",
        "x-roboflow-key",
        "content-type",
    ):
        assert header in allowed
    assert "access-control-allow-credentials" not in response.headers
