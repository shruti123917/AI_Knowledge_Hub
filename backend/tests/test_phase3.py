"""Phase 3 tests for document validation, extraction, cleaning, chunking, embeddings, and ingestion."""

import io
from pathlib import Path
from uuid import uuid4

from docx import Document as DocxDocument
from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
from pptx import Presentation
import pymupdf
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database.session import dispose_engines
from app.main import create_app
from app.models.entities import Base, Document, DocumentChunk
from app.services import chunking_service, embedding_service, extraction_service, ingestion_service, storage_service
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.file_validation import sanitize_filename, validate_uploaded_file


def _make_pdf_bytes(pages: list[str], password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if password:
        data = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_128,
            user_pw=password,
            owner_pw=password,
        )
    else:
        data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx_bytes(slides: list[tuple[str, str | None]]) -> bytes:
    prs = Presentation()
    layout = prs.slide_layouts[1]
    for body_text, notes_text in slides:
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = body_text
        if notes_text:
            slide.notes_slide.notes_text_frame.text = notes_text
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


class _FakeEmbeddingModel:
    """Fast deterministic 384-d embedding model for API lifecycle tests."""

    def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
        vectors = []
        for idx, text in enumerate(texts):
            vec = [0.0] * 384
            vec[idx % 384] = 1.0
            vec[(len(text) + idx) % 384] += 0.5
            vectors.append(vec)
        return vectors


# ---------------------------------------------------------------------------
# 1. Extraction Tests (PDF, DOCX, PPTX, TXT & edge cases)
# ---------------------------------------------------------------------------


def test_pdf_extraction_preserves_pages_and_handles_edge_cases() -> None:
    pdf_bytes = _make_pdf_bytes(["Page one discusses transformers.", "Page two covers pgvector."])
    result = extraction_service.extract_pdf(pdf_bytes)
    assert result.total_pages == 2
    assert result.file_type == "pdf"
    assert [s.page_number for s in result.sections] == [1, 2]
    assert "transformers" in result.sections[0].text
    assert "pgvector" in result.sections[1].text

    # Corrupted PDF
    with pytest.raises(extraction_service.DocumentExtractionError, match="corrupted"):
        extraction_service.extract_pdf(b"%PDF-1.4\ncorrupted-bytes")

    # Password-protected PDF
    locked_bytes = _make_pdf_bytes(["Secret page"], password="pass123")
    with pytest.raises(extraction_service.DocumentExtractionError, match="password-protected"):
        extraction_service.extract_pdf(locked_bytes)

    # Scanned / image-only PDF (no extractable text)
    scanned_bytes = _make_pdf_bytes([""])
    with pytest.raises(extraction_service.DocumentExtractionError, match="OCR is not available yet"):
        extraction_service.extract_pdf(scanned_bytes)


def test_docx_extraction_paragraphs_tables_and_errors() -> None:
    docx_bytes = _make_docx_bytes(
        paragraphs=["Introduction to Knowledge Hub."],
        table_rows=[["Model", "Dimensions"], ["all-MiniLM-L6-v2", "384"]],
    )
    result = extraction_service.extract_docx(docx_bytes)
    assert result.file_type == "docx"
    assert "Introduction to Knowledge Hub." in result.full_text
    assert "all-MiniLM-L6-v2 | 384" in result.full_text

    with pytest.raises(extraction_service.DocumentExtractionError):
        extraction_service.extract_docx(b"not-a-docx")

    empty_docx = _make_docx_bytes(paragraphs=[""])
    with pytest.raises(extraction_service.DocumentExtractionError, match="no extractable text"):
        extraction_service.extract_docx(empty_docx)


def test_pptx_extraction_slides_notes_and_errors() -> None:
    pptx_bytes = _make_pptx_bytes(
        [
            ("Slide One Architecture", "Speaker note for slide 1"),
            ("Slide Two Retrieval", None),
        ]
    )
    result = extraction_service.extract_pptx(pptx_bytes)
    assert result.file_type == "pptx"
    assert result.total_pages == 2
    assert [s.page_number for s in result.sections] == [1, 2]
    assert "Speaker note for slide 1" in result.sections[0].text
    assert "Slide Two Retrieval" in result.sections[1].text

    with pytest.raises(extraction_service.DocumentExtractionError):
        extraction_service.extract_pptx(b"not-a-pptx")


def test_txt_extraction_valid_empty_and_binary() -> None:
    res = extraction_service.extract_txt("Hello\nWorld".encode("utf-8"))
    assert res.file_type == "txt"
    assert res.full_text == "Hello\nWorld"

    with pytest.raises(extraction_service.DocumentExtractionError, match="empty"):
        extraction_service.extract_txt(b"")

    with pytest.raises(extraction_service.DocumentExtractionError, match="whitespace"):
        extraction_service.extract_txt(b"   \n\t  ")

    with pytest.raises(extraction_service.DocumentExtractionError, match="Binary"):
        extraction_service.extract_txt(b"abc\x00def")


# ---------------------------------------------------------------------------
# 2. File Validation Tests
# ---------------------------------------------------------------------------


def test_file_validation_and_filename_sanitization() -> None:
    settings = Settings(MAX_UPLOAD_SIZE_MB=1)
    _, safe, title = sanitize_filename("../../Research Paper (2026)!.pdf")
    assert "/" not in safe and "\\" not in safe and ".." not in safe
    assert safe.endswith(".pdf")
    assert "Research Paper" in title

    # Empty file rejected
    with pytest.raises(HTTPException) as empty_exc:
        validate_uploaded_file("notes.txt", "text/plain", b"", settings)
    assert empty_exc.value.status_code == 400

    # Unsupported extension rejected
    with pytest.raises(HTTPException) as ext_exc:
        validate_uploaded_file("script.exe", "application/octet-stream", b"MZ", settings)
    assert ext_exc.value.status_code == 400

    # Oversized file rejected
    oversized = b"a" * (settings.max_upload_size_bytes + 1)
    with pytest.raises(HTTPException) as size_exc:
        validate_uploaded_file("big.txt", "text/plain", oversized, settings)
    assert size_exc.value.status_code == 413

    # Spoofed PDF magic bytes rejected
    with pytest.raises(HTTPException) as sig_exc:
        validate_uploaded_file("fake.pdf", "application/pdf", b"not actually a pdf", settings)
    assert sig_exc.value.status_code == 400


# ---------------------------------------------------------------------------
# 3. Text Cleaning & Chunking Tests
# ---------------------------------------------------------------------------


def test_text_cleaning_and_overlapping_chunking() -> None:
    dirty = "Line   one\r\n\r\n\r\n\r\nword-\nwrap   test\u00a0here\x00!"
    cleaned = chunking_service.clean_text(dirty)
    assert "\r" not in cleaned
    assert "\x00" not in cleaned
    assert "wordwrap test here!" in cleaned

    # Create ~2000 tokens across 2 pages to verify ~800-token chunks & ~150-token overlap
    p1_sentences = [f"Sentence {i} explains semantic retrieval and embeddings clearly." for i in range(95)]
    p2_sentences = [f"Second page item {i} analyzes experimental evaluation metrics." for i in range(95)]
    sections = [
        extraction_service.ExtractedSection(text="\n\n".join(p1_sentences), page_number=1),
        extraction_service.ExtractedSection(text="\n\n".join(p2_sentences), page_number=2),
    ]

    chunks = chunking_service.chunk_sections(sections, target_tokens=800, overlap_tokens=150)
    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.content.strip() for c in chunks)
    assert chunks[0].page_number == 1
    assert any(c.page_number == 2 for c in chunks)
    # Every chunk except possibly small tail stays near/under target
    assert all(c.token_count <= 820 for c in chunks)
    # Adjacent chunks share overlapping trailing text from the previous chunk
    tail_line = chunks[0].content.splitlines()[-1]
    assert tail_line in chunks[1].content


# ---------------------------------------------------------------------------
# 4. Real Local Embedding Model Tests (384-d CPU Batch Generation)
# ---------------------------------------------------------------------------


def test_local_sentence_transformer_embedding_dimensions_and_batching() -> None:
    settings = Settings(
        EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2",
        EMBEDDING_DIMENSION=384,
        EMBEDDING_DEVICE="cpu",
        EMBEDDING_BATCH_SIZE=2,
    )
    vectors = embedding_service.generate_embeddings(
        [
            "Transformers rely on self-attention mechanisms.",
            "PostgreSQL pgvector stores 384-dimensional embeddings.",
            "PyMuPDF extracts text from multi-page PDF documents.",
        ],
        settings=settings,
    )
    assert len(vectors) == 3
    assert all(len(v) == 384 for v in vectors)
    assert all(isinstance(x, float) for x in vectors[0])


# ---------------------------------------------------------------------------
# 5. Mocked Storage + SQLite End-to-End Ingestion, Retry & Delete Tests
# ---------------------------------------------------------------------------


def test_upload_persist_retry_ownership_and_delete_lifecycle(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase3_test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)

    # In-memory simulated Supabase Storage bucket
    storage_store: dict[str, bytes] = {}
    bucket_created = {"exists": True}

    def storage_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/storage/v1/bucket/knowledge-documents" and request.method == "GET":
            return httpx.Response(200 if bucket_created["exists"] else 404, json={"name": "knowledge-documents"})
        if path == "/storage/v1/bucket" and request.method == "POST":
            bucket_created["exists"] = True
            return httpx.Response(200, json={"name": "knowledge-documents"})
        prefix = "/storage/v1/object/knowledge-documents/"
        if path.startswith(prefix):
            obj_key = path[len(prefix):]
            if request.method == "POST":
                storage_store[obj_key] = request.content
                return httpx.Response(200, json={"Key": obj_key})
            if request.method == "GET":
                if obj_key not in storage_store:
                    return httpx.Response(404, json={"error": "Not found"})
                return httpx.Response(200, content=storage_store[obj_key])
            if request.method == "DELETE":
                storage_store.pop(obj_key, None)
                return httpx.Response(200, json={"message": "Deleted"})
        return httpx.Response(500)

    mock_http = httpx.Client(transport=httpx.MockTransport(storage_handler))
    fake_model = _FakeEmbeddingModel()

    # Patch storage client & embedding model cleanly inside ingestion/document tests
    monkeypatch.setattr(
        storage_service,
        "upload_file_bytes",
        lambda settings, storage_path, content, content_type, http_client=None: storage_service.__dict__["ensure_private_bucket"](settings, http_client=mock_http)
        or storage_store.__setitem__(storage_path, content)
        or storage_path,
    )
    monkeypatch.setattr(
        storage_service,
        "download_file_bytes",
        lambda settings, storage_path, http_client=None: storage_store[storage_path],
    )
    monkeypatch.setattr(
        storage_service,
        "delete_file",
        lambda settings, storage_path, http_client=None: (storage_store.pop(storage_path, None) is not None) or True,
    )
    monkeypatch.setattr(
        embedding_service,
        "get_embedding_model",
        lambda settings: fake_model,
    )

    user_a = AuthenticatedUser(id=uuid4(), email="alice@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="bob@example.com", role="authenticated")
    active_user = {"current": user_a}

    settings = Settings(
        DATABASE_URL=db_url,
        SUPABASE_URL="https://demo.supabase.co",
        SUPABASE_SERVICE_ROLE_KEY="service-role-key",
    )
    app = create_app(settings)
    app.dependency_overrides[get_current_user] = lambda: active_user["current"]
    client = TestClient(app)

    # 1. Upload valid PDF + scanned PDF in one request
    valid_pdf = _make_pdf_bytes(["Research paper abstract on dense retrieval.", "Methodology section."])
    scanned_pdf = _make_pdf_bytes([""])

    upload_resp = client.post(
        "/api/v1/documents/upload",
        files=[
            ("files", ("dense_retrieval.pdf", valid_pdf, "application/pdf")),
            ("files", ("scanned_paper.pdf", scanned_pdf, "application/pdf")),
        ],
        data={"category": "Research Paper"},
    )
    assert upload_resp.status_code == 201
    payload = upload_resp.json()
    assert payload["total_uploaded"] == 2
    assert payload["completed_count"] == 1
    assert payload["failed_count"] == 1

    ok_item = payload["items"][0]
    fail_item = payload["items"][1]
    assert ok_item["processing_status"] == "completed"
    assert ok_item["total_pages"] == 2
    assert ok_item["chunk_count"] >= 1
    assert fail_item["processing_status"] == "failed"
    assert "OCR is not available yet" in fail_item["error_message"]

    # Verify DB chunks & private storage paths
    from uuid import UUID

    ok_uuid = UUID(ok_item["id"])
    fail_uuid = UUID(fail_item["id"])

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        ok_chunks = db.execute(
            select(DocumentChunk).where(
                DocumentChunk.document_id == ok_uuid,
                DocumentChunk.user_id == user_a.id,
            )
        ).scalars().all()
        assert len(ok_chunks) == ok_item["chunk_count"]
        assert all(len(c.embedding) == 384 for c in ok_chunks)
        assert all(c.page_number in (1, 2) for c in ok_chunks)

        failed_doc_row = db.get(Document, fail_uuid)
        assert failed_doc_row.processing_status == "failed"
        failed_chunks = db.execute(
            select(DocumentChunk).where(DocumentChunk.document_id == fail_uuid)
        ).scalars().all()
        assert len(failed_chunks) == 0

    assert len(storage_store) == 2
    assert all(key.startswith(f"{user_a.id}/") for key in storage_store)

    # 2. Retry completed document -> replaces chunks cleanly without duplicates
    retry_resp = client.post(f"/api/v1/documents/{ok_item['id']}/retry")
    assert retry_resp.status_code == 200
    assert retry_resp.json()["processing_status"] == "completed"
    assert retry_resp.json()["chunk_count"] == ok_item["chunk_count"]

    # 3. User B cannot retry or delete User A's document
    active_user["current"] = user_b
    assert client.post(f"/api/v1/documents/{ok_item['id']}/retry").status_code == 404
    assert client.delete(f"/api/v1/documents/{ok_item['id']}").status_code == 404

    # 4. User A deletes document -> deletes DB row, chunks, and private Storage file
    active_user["current"] = user_a
    del_resp = client.delete(f"/api/v1/documents/{ok_item['id']}")
    assert del_resp.status_code == 200
    assert len(storage_store) == 1  # only scanned_paper remains

    with SessionLocal() as db:
        remaining_chunks = db.execute(select(DocumentChunk)).scalars().all()
        assert len(remaining_chunks) == 0

    mock_http.close()
    engine.dispose()
    dispose_engines()


def test_document_chunk_insert_sql_excludes_search_tsv() -> None:
    """Ensure SQLAlchemy never emits `search_tsv` in PostgreSQL INSERT or UPDATE SQL."""
    from sqlalchemy import insert, update
    from sqlalchemy.dialects import postgresql

    insert_sql = str(
        insert(DocumentChunk)
        .values(
            document_id=uuid4(),
            user_id=uuid4(),
            chunk_index=0,
            page_number=1,
            content="PostgreSQL generated tsvector test",
            embedding=[0.01] * 384,
        )
        .compile(dialect=postgresql.dialect())
    )
    insert_cols = insert_sql.split("(", 1)[1].split(")", 1)[0]
    for required_col in ("document_id", "user_id", "chunk_index", "page_number", "content", "embedding"):
        assert required_col in insert_cols
    assert "search_tsv" not in insert_cols

    update_sql = str(
        update(DocumentChunk)
        .values(content="Updated content")
        .compile(dialect=postgresql.dialect())
    )
    assert "search_tsv" not in update_sql


def test_failed_chunk_persistence_rolls_back_and_marks_failed(tmp_path: Path, monkeypatch) -> None:
    """Verify DB failure during chunk persistence rolls back partial chunks and marks document failed."""
    from sqlalchemy.exc import IntegrityError

    db_path = tmp_path / "phase3_rollback.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    user_id = uuid4()
    with SessionLocal() as db:
        doc = Document(
            user_id=user_id,
            title="Rollback Check",
            original_filename="rollback.txt",
            file_type="txt",
            file_size_bytes=64,
            processing_status="uploaded",
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        def failing_replace(session, document, chunks, embeddings):
            session.add(
                DocumentChunk(
                    document_id=document.id,
                    user_id=document.user_id,
                    chunk_index=0,
                    page_number=None,
                    content="Partial chunk that must be rolled back",
                    embedding=embeddings[0],
                )
            )
            session.flush()
            raise IntegrityError("INSERT", {}, Exception("simulated db error"))

        monkeypatch.setattr(ingestion_service, "_replace_document_chunks", failing_replace)

        count = ingestion_service.process_document_bytes(
            db=db,
            document=doc,
            file_bytes=b"Valid text content for rollback test.",
            settings=Settings(),
            embedding_model_override=_FakeEmbeddingModel(),
        )
        assert count == 0
        assert doc.processing_status == "failed"
        assert "Failed to persist document chunks" in (doc.error_message or "")

        remaining = db.execute(
            select(DocumentChunk).where(DocumentChunk.document_id == doc.id)
        ).scalars().all()
        assert len(remaining) == 0

    engine.dispose()


def test_live_supabase_chunk_insert_generates_search_tsv() -> None:
    """Run an actual multi-chunk ORM insert against live Supabase PostgreSQL (rolled back cleanly)."""
    from sqlalchemy import event, text
    from sqlalchemy.orm import Session
    from app.config import get_settings
    from app.database.session import get_engine
    from app.services.chunking_service import ChunkItem

    settings = get_settings()
    if not settings.is_database_configured:
        pytest.skip("DATABASE_URL is not configured.")

    engine = get_engine(settings)
    executed_inserts: list[str] = []

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        if "INSERT INTO document_chunks" in statement:
            executed_inserts.append(statement)

    event.listen(engine, "before_cursor_execute", capture_sql)
    try:
        with engine.connect() as conn:
            trans = conn.begin()
            try:
                user_row = conn.execute(text("SELECT id FROM auth.users LIMIT 1")).fetchone()
                if user_row is None:
                    pytest.skip("No auth.users row available for FK verification.")

                user_id = user_row[0]
                db = Session(bind=conn)
                doc = Document(
                    user_id=user_id,
                    title="Live pgvector & search_tsv regression",
                    original_filename="regression.txt",
                    file_type="txt",
                    file_size_bytes=120,
                    processing_status="processing",
                )
                db.add(doc)
                db.flush()

                chunks = [
                    ChunkItem(
                        chunk_index=0,
                        page_number=1,
                        content="Semantic search combines pgvector embeddings with PostgreSQL full-text search.",
                        token_count=12,
                    ),
                    ChunkItem(
                        chunk_index=1,
                        page_number=2,
                        content="Generated columns automatically index document tokens cleanly.",
                        token_count=10,
                    ),
                ]
                embeddings = [[0.01] * 384, [0.02] * 384]

                ingestion_service._replace_document_chunks(db, doc, chunks, embeddings)
                db.flush()

                assert len(executed_inserts) >= 1
                for sql in executed_inserts:
                    insert_cols = sql.split("(", 1)[1].split(")", 1)[0]
                    for required_col in ("document_id", "user_id", "chunk_index", "page_number", "content", "embedding"):
                        assert required_col in insert_cols
                    assert "search_tsv" not in insert_cols

                rows = conn.execute(
                    text(
                        "SELECT chunk_index, search_tsv::text, embedding::text "
                        "FROM public.document_chunks "
                        "WHERE document_id = :doc_id ORDER BY chunk_index"
                    ),
                    {"doc_id": doc.id},
                ).fetchall()

                assert len(rows) == 2
                assert rows[0][1] is not None and "pgvector" in rows[0][1]
                assert rows[1][1] is not None and "generat" in rows[1][1]
                assert rows[0][2].startswith("[") and len(rows[0][2].split(",")) == 384
            finally:
                trans.rollback()
    finally:
        event.remove(engine, "before_cursor_execute", capture_sql)
        dispose_engines()
