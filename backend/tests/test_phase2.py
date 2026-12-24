"""Phase 2 tests for database connectivity, Supabase Auth verification, collections, documents, and ownership."""

from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.database.session import check_database_connection, dispose_engines, normalize_database_url
from app.main import create_app
from app.models.entities import Base, Document
from app.utils.auth import AuthenticatedUser, get_current_user, verify_supabase_token


@pytest.fixture()
def test_db_path(tmp_path: Path) -> Path:
    return tmp_path / "phase2_test.db"


@pytest.fixture()
def db_url(test_db_path: Path) -> str:
    return f"sqlite:///{test_db_path.as_posix()}"


@pytest.fixture()
def seeded_engine(db_url: str):
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()
    dispose_engines()


def test_normalize_database_url_adds_psycopg_and_ssl() -> None:
    normalized = normalize_database_url("postgresql://postgres:pw@db.example.supabase.co:5432/postgres")
    assert normalized.startswith("postgresql+psycopg://")
    assert "sslmode=require" in normalized

    local = normalize_database_url("postgres://postgres:pw@127.0.0.1:5432/postgres")
    assert local == "postgresql+psycopg://postgres:pw@127.0.0.1:5432/postgres"


def test_check_database_connection_handles_unconfigured_and_connected(seeded_engine, db_url: str) -> None:
    unconfigured_ok, unconfigured_msg = check_database_connection(Settings(DATABASE_URL=""))
    assert unconfigured_ok is False
    assert "not configured" in unconfigured_msg.lower()

    connected_ok, connected_msg = check_database_connection(Settings(DATABASE_URL=db_url))
    assert connected_ok is True
    assert "connected" in connected_msg.lower()

    bad_ok, bad_msg = check_database_connection(
        Settings(DATABASE_URL="postgresql://baduser:supersecretpw@127.0.0.1:1/nodb")
    )
    assert bad_ok is False
    assert "supersecretpw" not in bad_msg


def test_verify_supabase_token_handles_valid_invalid_and_unconfigured() -> None:
    user_id = str(uuid4())
    settings = Settings(
        SUPABASE_URL="https://demo.supabase.co",
        SUPABASE_SERVICE_ROLE_KEY="service-key",
    )

    def valid_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/auth/v1/user"
        assert request.headers["authorization"] == "Bearer valid-jwt"
        assert request.headers["apikey"] == "service-key"
        return httpx.Response(200, json={"id": user_id, "email": "alice@example.com", "role": "authenticated"})

    with httpx.Client(transport=httpx.MockTransport(valid_handler)) as client:
        user = verify_supabase_token("valid-jwt", settings, http_client=client)
        assert str(user.id) == user_id
        assert user.email == "alice@example.com"

    def invalid_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"message": "Invalid JWT"})

    with httpx.Client(transport=httpx.MockTransport(invalid_handler)) as client:
        with pytest.raises(Exception) as exc_info:
            verify_supabase_token("expired-jwt", settings, http_client=client)
        assert exc_info.value.status_code == 401

    with pytest.raises(Exception) as unconf_exc:
        verify_supabase_token("any-jwt", Settings(SUPABASE_URL="", SUPABASE_SERVICE_ROLE_KEY=""))
    assert unconf_exc.value.status_code == 503


def test_protected_endpoints_require_auth_token(seeded_engine, db_url: str) -> None:
    app = create_app(Settings(DATABASE_URL=db_url, SUPABASE_URL="https://demo.supabase.co", SUPABASE_SERVICE_ROLE_KEY="key"))
    client = TestClient(app)

    assert client.get("/api/v1/collections").status_code == 401
    assert client.get("/api/v1/documents").status_code == 401
    assert client.get("/api/v1/dashboard/summary").status_code == 401


def test_collections_documents_and_user_isolation(seeded_engine, db_url: str) -> None:
    user_a = AuthenticatedUser(id=uuid4(), email="alice@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="bob@example.com", role="authenticated")

    # Seed document rows directly in DB to simulate existing Supabase document metadata
    SessionLocal = sessionmaker(bind=seeded_engine)
    with SessionLocal() as db:  # type: Session
        doc_a1 = Document(
            user_id=user_a.id,
            title="Attention Is All You Need",
            original_filename="attention.pdf",
            file_type="pdf",
            file_size_bytes=204800,
            category="Research Paper",
            processing_status="processed",
            total_pages=15,
        )
        doc_a2 = Document(
            user_id=user_a.id,
            title="NLP Lecture Notes",
            original_filename="nlp_notes.docx",
            file_type="docx",
            file_size_bytes=42000,
            category="Study Notes",
            processing_status="pending",
            total_pages=6,
        )
        doc_b1 = Document(
            user_id=user_b.id,
            title="Bob Confidential Draft",
            original_filename="secret.txt",
            file_type="txt",
            file_size_bytes=1024,
            category="Study Notes",
            processing_status="processed",
        )
        db.add_all([doc_a1, doc_a2, doc_b1])
        db.commit()
        doc_a1_id = str(doc_a1.id)
        doc_a2_id = str(doc_a2.id)
        doc_b1_id = str(doc_b1.id)

    active_user = {"current": user_a}
    app = create_app(Settings(DATABASE_URL=db_url))
    app.dependency_overrides[get_current_user] = lambda: active_user["current"]
    client = TestClient(app)

    # 1. Create & list collections for User A
    create_resp = client.post(
        "/api/v1/collections",
        json={"name": "Transformers", "description": "Core LLM architecture papers"},
    )
    assert create_resp.status_code == 201
    collection_id = create_resp.json()["id"]

    # Duplicate collection name rejected with 409
    dup_resp = client.post("/api/v1/collections", json={"name": "transformers"})
    assert dup_resp.status_code == 409

    # 2. Assign User A's document to collection and verify counts
    patch_doc = client.patch(
        f"/api/v1/documents/{doc_a1_id}",
        json={"collection_id": collection_id, "title": "Attention Is All You Need (2017)"},
    )
    assert patch_doc.status_code == 200
    assert patch_doc.json()["collection_name"] == "Transformers"
    assert patch_doc.json()["title"] == "Attention Is All You Need (2017)"

    col_list = client.get("/api/v1/collections")
    assert col_list.status_code == 200
    assert col_list.json()["total"] == 1
    assert col_list.json()["items"][0]["document_count"] == 1

    # 3. Filter documents for User A
    filtered = client.get("/api/v1/documents", params={"search": "Attention", "collection_id": collection_id})
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["id"] == doc_a1_id

    # 4. Dashboard summary shows real User A counts only
    summary_a = client.get("/api/v1/dashboard/summary")
    assert summary_a.status_code == 200
    assert summary_a.json()["total_documents"] == 2
    assert summary_a.json()["total_collections"] == 1
    assert summary_a.json()["research_papers_count"] == 1
    assert summary_a.json()["notes_count"] == 1

    # 5. Switch to User B and verify complete isolation
    active_user["current"] = user_b

    assert client.get("/api/v1/collections").json()["total"] == 0
    docs_b = client.get("/api/v1/documents").json()
    assert docs_b["total"] == 1
    assert docs_b["items"][0]["id"] == doc_b1_id

    # User B cannot read, modify, or delete User A's resources
    assert client.get(f"/api/v1/documents/{doc_a1_id}").status_code == 404
    assert client.patch(f"/api/v1/documents/{doc_a1_id}", json={"title": "Hacked"}).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_a1_id}").status_code == 404
    assert client.patch(f"/api/v1/collections/{collection_id}", json={"name": "Stolen"}).status_code == 404
    assert client.delete(f"/api/v1/collections/{collection_id}").status_code == 404

    # User B cannot attach their own document to User A's collection
    cross_link = client.patch(
        f"/api/v1/documents/{doc_b1_id}",
        json={"collection_id": collection_id},
    )
    assert cross_link.status_code == 404

    # 6. Switch back to User A and test collection update + delete and document delete
    active_user["current"] = user_a

    rename_col = client.patch(
        f"/api/v1/collections/{collection_id}",
        json={"name": "Foundational Transformers", "description": "Updated"},
    )
    assert rename_col.status_code == 200
    assert rename_col.json()["name"] == "Foundational Transformers"

    del_col = client.delete(f"/api/v1/collections/{collection_id}")
    assert del_col.status_code == 200

    # Document remains intact with collection_id cleared
    doc_after_col_del = client.get(f"/api/v1/documents/{doc_a1_id}")
    assert doc_after_col_del.status_code == 200
    assert doc_after_col_del.json()["collection_id"] is None

    # Delete a document
    del_doc = client.delete(f"/api/v1/documents/{doc_a2_id}")
    assert del_doc.status_code == 200
    assert client.get(f"/api/v1/documents/{doc_a2_id}").status_code == 404


def test_live_supabase_dashboard_summary_query() -> None:
    """Verify dashboard summary, document listing, and collection listing execute cleanly on live PostgreSQL."""
    from sqlalchemy import text
    from app.config import get_settings
    from app.database.session import get_engine
    from app.services import collection_service, document_service

    settings = get_settings()
    if not settings.is_database_configured:
        pytest.skip("DATABASE_URL is not configured.")

    engine = get_engine(settings)
    try:
        with engine.connect() as conn:
            trans = conn.begin()
            try:
                user_row = conn.execute(text("SELECT id, email FROM auth.users LIMIT 1")).fetchone()
                if user_row is None:
                    pytest.skip("No auth.users row available.")

                user = AuthenticatedUser(id=user_row[0], email=user_row[1], role="authenticated")
                db = Session(bind=conn)

                # Seed temporary documents (including NULL category) inside rolled-back transaction
                db.add_all(
                    [
                        Document(
                            user_id=user.id,
                            title="Temp Paper",
                            original_filename="paper.pdf",
                            file_type="pdf",
                            category="Research Paper",
                            processing_status="completed",
                        ),
                        Document(
                            user_id=user.id,
                            title="Temp Uncategorized",
                            original_filename="note.txt",
                            file_type="txt",
                            category=None,
                            processing_status="completed",
                        ),
                    ]
                )
                db.flush()

                summary = document_service.get_dashboard_summary(db, user)
                assert summary.total_documents >= 2
                assert summary.research_papers_count >= 1
                assert any(item.category == "Uncategorized" for item in summary.category_distribution)

                docs = document_service.list_documents(db, user)
                assert docs.total >= 2

                cols = collection_service.list_collections(db, user)
                assert isinstance(cols, list)
            finally:
                trans.rollback()
    finally:
        dispose_engines()
