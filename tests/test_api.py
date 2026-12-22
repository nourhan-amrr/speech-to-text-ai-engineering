from pathlib import Path

import soundfile as sf

from conftest import tone


def post(client, path: Path, name: str = "a.wav", **data):
    with path.open("rb") as handle:
        return client.post("/api/transcribe", files={"file": (name, handle)}, data=data)


def test_health_and_options(client) -> None:
    assert client.get("/health").json()["status"] == "ok"
    body = client.get("/api/options").json()
    assert body["engines"][0]["name"] == "fake"
    assert ".wav" in body["extensions"]


def test_transcribe_with_reference(client, wav) -> None:
    body = post(client, wav, reference="hello there world").json()
    assert body["text"] == "hello world"
    assert body["audio_seconds"] == 1.0
    assert round(body["wer"], 3) == 0.333
    assert body["rtf"] >= 0


def test_no_reference_means_no_scores(client, wav) -> None:
    assert post(client, wav).json()["wer"] is None


def test_errors_are_structured(client, wav, tmp_path) -> None:
    broken = tmp_path / "bad.wav"
    broken.write_bytes(b"nope")
    long = tmp_path / "long.wav"
    sf.write(long, tone(seconds=6), 16_000)
    cases = [
        (post(client, wav, name="a.exe"), 415, "unsupported_format"),
        (post(client, broken), 422, "invalid_audio"),
        (post(client, long), 413, "audio_too_long"),
        (post(client, wav, engine="nope"), 422, "invalid_request"),
        (post(client, wav, preprocessing="nope"), 422, "invalid_request"),
        (post(client, wav, language="../x"), 422, "invalid_request"),
        (client.post("/api/transcribe", data={"engine": "fake"}), 422, "invalid_request"),
    ]
    for response, status, code in cases:
        assert (response.status_code, response.json()["error"]["code"]) == (status, code)
        assert response.headers["X-Request-ID"]


def test_upload_limit(client, tmp_path) -> None:
    big = tmp_path / "big.wav"
    big.write_bytes(b"0" * (2 * 1024 * 1024))
    assert post(client, big).status_code == 413


def test_length_required(client) -> None:
    response = client.post("/api/transcribe", content=iter([b"abc"]))
    assert response.status_code == 411


def test_engine_failure_hides_internals(client, engine, wav) -> None:
    engine.error = RuntimeError("secret internal detail")
    response = post(client, wav)
    assert response.status_code == 502
    assert "secret" not in response.text


def test_busy(client, wav) -> None:
    service = client.app.state.service
    service.settings.queue_timeout_seconds = 0
    assert service._slots.acquire()
    try:
        assert post(client, wav).status_code == 503
    finally:
        service._slots.release()


def test_frontend_served(client) -> None:
    page = client.get("/")
    assert "Speech to Text" in page.text
    assert "default-src 'self'" in page.headers["Content-Security-Policy"]
    assert client.get("/static/app.js").status_code == 200
