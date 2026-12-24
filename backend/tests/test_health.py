"""Phase 1 tests for FastAPI configuration, health checks, and system status."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_root_endpoint() -> None:
    app = create_app(Settings())
    client = TestClient(app)

    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "AI Knowledge Hub"
    assert payload["api_v1"] == "/api/v1"


def test_health_endpoints() -> None:
    app = create_app(Settings())
    client = TestClient(app)

    for path in ("/health", "/api/v1/health"):
        response = client.get(path)
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["app_name"] == "AI Knowledge Hub"
        assert "timestamp" in payload


def test_system_status_hides_secrets_and_exposes_config() -> None:
    settings = Settings(
        SUPABASE_URL="https://example.supabase.co",
        SUPABASE_ANON_KEY="secret-anon-key",
        OPENROUTER_API_KEY="sk-or-secret-key",
    )
    app = create_app(settings)
    client = TestClient(app)

    response = client.get("/api/v1/system/status")
    assert response.status_code == 200
    payload = response.json()

    assert payload["integrations"]["supabase_configured"] is True
    assert payload["integrations"]["openrouter_configured"] is True
    assert payload["allowed_extensions"] == [".pdf", ".docx", ".pptx", ".txt"]
    assert payload["max_upload_size_mb"] == 25
    assert "secret-anon-key" not in response.text
    assert "sk-or-secret-key" not in response.text
