"""Document text extraction service for PDF, DOCX, PPTX, and TXT files."""

from dataclasses import dataclass, field
import io
import zipfile

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
import pymupdf
from pptx import Presentation
from pptx.exc import PackageNotFoundError as PptxPackageNotFoundError


class DocumentExtractionError(Exception):
    """Raised when document text extraction cannot produce usable text."""


@dataclass(frozen=True)
class ExtractedSection:
    """Extracted text segment with optional page or slide reference."""

    text: str
    page_number: int | None = None
    source_label: str | None = None


@dataclass(frozen=True)
class ExtractionResult:
    """Structured extraction output across all supported formats."""

    sections: list[ExtractedSection]
    full_text: str
    total_pages: int | None
    file_type: str
    metadata: dict[str, object] = field(default_factory=dict)


def extract_pdf(file_bytes: bytes) -> ExtractionResult:
    """Extract text per page from a PDF using PyMuPDF."""
    if not file_bytes:
        raise DocumentExtractionError("The PDF file is empty.")

    try:
        pdf_doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError("The PDF file is corrupted or unreadable.") from exc

    try:
        if pdf_doc.needs_pass:
            raise DocumentExtractionError(
                "This PDF is password-protected. Please unlock it before uploading."
            )

        total_pages = len(pdf_doc)
        if total_pages == 0:
            raise DocumentExtractionError("The PDF document contains zero pages.")

        sections: list[ExtractedSection] = []
        for page_index in range(total_pages):
            page = pdf_doc.load_page(page_index)
            page_text = (page.get_text("text") or "").strip()
            if page_text:
                sections.append(
                    ExtractedSection(
                        text=page_text,
                        page_number=page_index + 1,
                        source_label=f"Page {page_index + 1}",
                    )
                )

        if not sections:
            raise DocumentExtractionError(
                "No extractable text was found in this PDF. It appears to be a scanned or "
                "image-only PDF, and OCR is not available yet."
            )

        full_text = "\n\n".join(sec.text for sec in sections)
        return ExtractionResult(
            sections=sections,
            full_text=full_text,
            total_pages=total_pages,
            file_type="pdf",
            metadata={
                "extractor": "pymupdf",
                "pages_with_text": len(sections),
                "total_pages": total_pages,
            },
        )
    finally:
        pdf_doc.close()


def _iter_docx_blocks(doc: DocxDocument):
    """Yield Paragraph and Table objects in true document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, doc)
        elif child.tag.endswith("}tbl"):
            yield Table(child, doc)


def extract_docx(file_bytes: bytes) -> ExtractionResult:
    """Extract paragraphs and table text from a Word (.docx) document."""
    if not file_bytes:
        raise DocumentExtractionError("The DOCX file is empty.")

    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except (PackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise DocumentExtractionError("The DOCX file is corrupted or unreadable.") from exc
    except Exception as exc:
        raise DocumentExtractionError("Unable to parse the DOCX document.") from exc

    blocks: list[str] = []
    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if text:
                blocks.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    blocks.append(" | ".join(row_cells))

    full_text = "\n\n".join(blocks).strip()
    if not full_text:
        raise DocumentExtractionError("The DOCX document contains no extractable text.")

    return ExtractionResult(
        sections=[ExtractedSection(text=full_text, page_number=None, source_label="Document")],
        full_text=full_text,
        total_pages=None,
        file_type="docx",
        metadata={
            "extractor": "python-docx",
            "block_count": len(blocks),
        },
    )


def extract_pptx(file_bytes: bytes) -> ExtractionResult:
    """Extract text frames, tables, and speaker notes per slide from a PowerPoint (.pptx) file."""
    if not file_bytes:
        raise DocumentExtractionError("The PPTX file is empty.")

    try:
        prs = Presentation(io.BytesIO(file_bytes))
    except (PptxPackageNotFoundError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise DocumentExtractionError("The PPTX file is corrupted or unreadable.") from exc
    except Exception as exc:
        raise DocumentExtractionError("Unable to parse the PPTX presentation.") from exc

    total_slides = len(prs.slides)
    if total_slides == 0:
        raise DocumentExtractionError("The PPTX presentation contains zero slides.")

    sections: list[ExtractedSection] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []

        for shape in slide.shapes:
            if shape.has_text_frame:
                text = "\n".join(
                    p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()
                ).strip()
                if text:
                    parts.append(text)

            if shape.has_table:
                for row in shape.table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        parts.append(" | ".join(row_cells))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Speaker Notes] {notes}")

        slide_text = "\n\n".join(parts).strip()
        if slide_text:
            sections.append(
                ExtractedSection(
                    text=slide_text,
                    page_number=idx,
                    source_label=f"Slide {idx}",
                )
            )

    if not sections:
        raise DocumentExtractionError("The PPTX presentation contains no extractable text.")

    full_text = "\n\n".join(sec.text for sec in sections)
    return ExtractionResult(
        sections=sections,
        full_text=full_text,
        total_pages=total_slides,
        file_type="pptx",
        metadata={
            "extractor": "python-pptx",
            "slides_with_text": len(sections),
            "total_slides": total_slides,
        },
    )


def extract_txt(file_bytes: bytes) -> ExtractionResult:
    """Decode and extract text from a plain text (.txt) file."""
    if not file_bytes:
        raise DocumentExtractionError("The TXT file is empty.")

    if b"\x00" in file_bytes[:4096]:
        raise DocumentExtractionError("Binary content detected in TXT file.")

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise DocumentExtractionError("Unable to decode the TXT file character encoding.")

    cleaned = decoded.strip()
    if not cleaned:
        raise DocumentExtractionError("The TXT file contains only whitespace.")

    return ExtractionResult(
        sections=[ExtractedSection(text=cleaned, page_number=None, source_label="Text")],
        full_text=cleaned,
        total_pages=None,
        file_type="txt",
        metadata={"extractor": "python-text"},
    )


def extract_document(file_bytes: bytes, file_type: str) -> ExtractionResult:
    """Dispatch document extraction by normalized file extension/type."""
    normalized = file_type.strip().lower().lstrip(".")
    if normalized == "pdf":
        return extract_pdf(file_bytes)
    if normalized == "docx":
        return extract_docx(file_bytes)
    if normalized == "pptx":
        return extract_pptx(file_bytes)
    if normalized == "txt":
        return extract_txt(file_bytes)
    raise DocumentExtractionError(f"Unsupported file format: {file_type}")
