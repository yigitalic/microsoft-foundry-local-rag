"""Comprehensive 100% offline unit & integration tests for V4/ingestion/."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Optional

import openpyxl
import pytest
import requests
from docx import Document as DocxDocument

from V4.core.config import AppConfig, IngestionConfig
from V4.core.exceptions import IngestionError, SecurityError
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import ChunkLevel, FileType, SearchFilter
from V4.ingestion import (
    HierarchicalChunker,
    IngestionPipeline,
    ParsedDocument,
    ParsedSegment,
    SafeWebScraper,
    compute_sha256_bytes,
    compute_sha256_file,
    detect_file_type,
    parse_file,
)
from V4.storage.database import DatabaseManager
from V4.storage.vector_index import VectorIndex


# ---------------------------------------------------------------------------
# Helpers for building offline test artifacts & fake HTTP sessions
# ---------------------------------------------------------------------------


def _build_minimal_two_page_pdf(page1_text: str, page2_text: str) -> bytes:
    """Create a minimal valid 2-page PDF with extractable Helvetica text."""
    def _escape_pdf_text(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    stream1 = f"BT /F1 12 Tf 72 720 Td ({_escape_pdf_text(page1_text)}) Tj ET".encode("latin-1")
    stream2 = f"BT /F1 12 Tf 72 720 Td ({_escape_pdf_text(page2_text)}) Tj ET".encode("latin-1")

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 7 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 7 0 R >> >> /Contents 6 0 R >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream1)} >>\nstream\n".encode("latin-1")
        + stream1
        + b"\nendstream\nendobj\n",
        f"6 0 obj\n<< /Length {len(stream2)} >>\nstream\n".encode("latin-1")
        + stream2
        + b"\nendstream\nendobj\n",
        b"7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(pdf)


class _FakeResponse:
    """Offline stand-in for ``requests.Response`` supporting streaming."""

    def __init__(
        self,
        status_code: int = 200,
        body: bytes = b"",
        headers: Optional[dict[str, str]] = None,
        chunks: Optional[list[bytes]] = None,
        encoding: str = "utf-8",
    ) -> None:
        self.status_code = status_code
        self._body = body
        self._chunks = chunks
        self.headers = headers or {}
        self.encoding = encoding
        self.closed = False

    def iter_content(self, chunk_size: int = 16384) -> Iterator[bytes]:
        if self._chunks is not None:
            for item in self._chunks:
                yield item
            return
        for idx in range(0, len(self._body), chunk_size):
            yield self._body[idx : idx + chunk_size]

    def close(self) -> None:
        self.closed = True


class _FakeSession:
    """Offline stand-in for ``requests.Session`` dispatching canned responses."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.requested_urls: list[str] = []

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.requested_urls.append(url)
        handler = self.routes.get(url)
        if handler is None:
            raise requests.ConnectionError(f"Unmocked URL: {url}")
        if isinstance(handler, Exception):
            raise handler
        if callable(handler):
            return handler(url, **kwargs)
        return handler


# ---------------------------------------------------------------------------
# 1. Multi-Format Parser Tests
# ---------------------------------------------------------------------------


def test_parse_txt_paragraphs_and_line_ranges(tmp_path: Path) -> None:
    sample = tmp_path / "notes.txt"
    sample.write_text(
        "Giriş Bilgileri:\n"
        "Birinci paragraf satır iki.\n"
        "Birinci paragraf satır üç.\n"
        "\n"
        "Kurulum:\n"
        "İkinci paragraf satır altı.\n",
        encoding="utf-8",
    )

    doc = parse_file(sample)
    assert doc.file_type == FileType.TEXT
    assert doc.sha256 == compute_sha256_file(sample)
    assert doc.sha256 == compute_sha256_bytes(sample.read_bytes())
    assert len(doc.segments) == 2
    assert doc.segments[0].section_path == "Giriş Bilgileri"
    assert doc.segments[0].line_start == 1
    assert doc.segments[0].line_end == 3
    assert doc.segments[1].section_path == "Kurulum"
    assert doc.segments[1].line_start == 5
    assert doc.segments[1].line_end == 6


def test_parse_markdown_heading_hierarchy_and_lines(tmp_path: Path) -> None:
    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "# Giriş\n"
        "Genel açıklama.\n"
        "## Kurulum\n"
        "Kurulum adımları.\n"
        "### Windows\n"
        "PowerShell ile kurun.\n"
        "## Kullanım\n"
        "Komut satırından çalıştırın.\n",
        encoding="utf-8",
    )

    doc = parse_file(md_file)
    assert doc.file_type == FileType.MARKDOWN
    assert doc.title == "Giriş"
    section_paths = [seg.section_path for seg in doc.segments]
    assert section_paths == [
        "Giriş",
        "Giriş > Kurulum",
        "Giriş > Kurulum > Windows",
        "Giriş > Kullanım",
    ]
    assert doc.segments[2].line_start == 5
    assert doc.segments[2].line_end == 6
    assert doc.segments[3].line_start == 7
    assert doc.segments[3].line_end == 8


def test_parse_python_ast_and_syntax_fallback(tmp_path: Path) -> None:
    py_file = tmp_path / "sample.py"
    py_file.write_text(
        "import math\n"
        "\n"
        "class Calculator:\n"
        "    def add(self, a: int, b: int) -> int:\n"
        "        return a + b\n"
        "\n"
        "def helper(x: int) -> int:\n"
        "    return x * 2\n"
        "\n"
        "async def fetch_data() -> str:\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )

    doc = parse_file(py_file)
    assert doc.file_type == FileType.PYTHON
    sections = {seg.section_path: (seg.line_start, seg.line_end) for seg in doc.segments}
    assert "module" in sections
    assert sections["class Calculator"] == (3, 5)
    assert sections["def helper"] == (7, 8)
    assert sections["async def fetch_data"] == (10, 11)

    broken_py = tmp_path / "broken.py"
    broken_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
    fallback_doc = parse_file(broken_py)
    assert len(fallback_doc.segments) == 1
    assert fallback_doc.segments[0].section_path == "module"
    assert fallback_doc.segments[0].line_start == 1


def test_parse_js_json_and_html(tmp_path: Path) -> None:
    js_file = tmp_path / "app.js"
    js_file.write_text(
        "import { x } from './x';\n"
        "export class Service {\n"
        "  run() { return 1; }\n"
        "}\n"
        "export async function loadItems() {\n"
        "  return [];\n"
        "}\n",
        encoding="utf-8",
    )
    js_doc = parse_file(js_file)
    assert js_doc.file_type == FileType.JAVASCRIPT
    js_sections = [seg.section_path for seg in js_doc.segments]
    assert "class Service" in js_sections
    assert "async function loadItems" in js_sections

    json_file = tmp_path / "config.json"
    json_file.write_text('{"service": {"port": 8000}, "features": ["rag", "sql"]}', encoding="utf-8")
    json_doc = parse_file(json_file)
    assert json_doc.file_type == FileType.JSON
    assert [seg.section_path for seg in json_doc.segments] == ["json.service", "json.features"]

    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><title>Test Sayfa</title><style>body{color:red;}</style></head>"
        "<body>"
        "<nav>Gezinme Menüsü</nav>"
        "<script>console.log('secret_script');</script>"
        "<h1>Ana Başlık</h1><p>Temiz içerik paragrafı.</p>"
        "<h2>Alt Başlık</h2><p>Detay metni.</p>"
        "<footer>Telif Hakkı</footer>"
        "</body></html>",
        encoding="utf-8",
    )
    html_doc = parse_file(html_file)
    assert html_doc.file_type == FileType.HTML
    assert html_doc.title == "Test Sayfa"
    assert "secret_script" not in html_doc.raw_text
    assert "Gezinme Menüsü" not in html_doc.raw_text
    assert "Telif Hakkı" not in html_doc.raw_text
    assert "Temiz içerik paragrafı." in html_doc.raw_text
    assert any(seg.section_path == "Ana Başlık > Alt Başlık" for seg in html_doc.segments)


def test_parse_csv_segments_and_table_schema(tmp_path: Path) -> None:
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text(
        "id,name,score\n"
        "1,Alpha,95.5\n"
        "2,Beta,\n",
        encoding="utf-8",
    )

    doc = parse_file(csv_file)
    assert doc.file_type == FileType.CSV
    assert len(doc.tables) == 1
    table = doc.tables[0]
    assert table.columns == ["id", "name", "score"]
    assert table.column_types == {"id": "INTEGER", "name": "TEXT", "score": "REAL"}
    assert table.row_count == 2
    assert table.rows[1]["score"] is None
    assert table.suggested_table_name.startswith("tab_")
    assert len(doc.segments) >= 1
    assert doc.segments[0].section_path == "Table: metrics"
    assert doc.segments[0].line_start == 1


def test_parse_xlsx_multi_sheet(tmp_path: Path) -> None:
    xlsx_file = tmp_path / "report.xlsx"
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Satislar"
    ws1.append(["Urun", "Adet", "Fiyat"])
    ws1.append(["Kalem", 10, 12.5])
    ws1.append(["Defter", 5, 45.0])

    ws2 = wb.create_sheet(title="Ekip")
    ws2.append(["Ad", "Rol"])
    ws2.append(["Ali", "Gelistirici"])
    wb.save(xlsx_file)

    doc = parse_file(xlsx_file)
    assert doc.file_type == FileType.XLSX
    assert len(doc.tables) == 2
    assert {t.sheet_name for t in doc.tables} == {"Satislar", "Ekip"}
    assert any(seg.section_path == "Sheet: Satislar" for seg in doc.segments)
    assert any(seg.section_path == "Sheet: Ekip" for seg in doc.segments)


def test_parse_docx_headings_paragraphs_and_table(tmp_path: Path) -> None:
    docx_file = tmp_path / "spec.docx"
    word = DocxDocument()
    word.add_heading("Proje Özeti", level=1)
    word.add_paragraph("Foundry Local çevrimdışı çalışır.")
    word.add_heading("Takvim", level=2)
    tbl = word.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Hafta"
    tbl.cell(0, 1).text = "Hedef"
    tbl.cell(1, 0).text = "1"
    tbl.cell(1, 1).text = "Mimari"
    word.save(docx_file)

    doc = parse_file(docx_file)
    assert doc.file_type == FileType.DOCX
    assert doc.title == "Proje Özeti"
    assert any(
        seg.section_path == "Proje Özeti" and "Foundry Local" in seg.content
        for seg in doc.segments
    )
    assert any(
        seg.section_path == "Proje Özeti > Takvim > Table" and "Mimari" in seg.content
        for seg in doc.segments
    )


def test_parse_pdf_two_pages(tmp_path: Path) -> None:
    pdf_file = tmp_path / "two_page.pdf"
    pdf_bytes = _build_minimal_two_page_pdf(
        "Hello Page One Content",
        "Hello Page Two Content",
    )
    pdf_file.write_bytes(pdf_bytes)

    doc = parse_file(pdf_file)
    assert doc.file_type == FileType.PDF
    assert len(doc.segments) == 2
    assert doc.segments[0].page_number == 1
    assert doc.segments[0].section_path == "Page 1"
    assert "Page One" in doc.segments[0].content
    assert doc.segments[1].page_number == 2
    assert doc.segments[1].section_path == "Page 2"
    assert "Page Two" in doc.segments[1].content


def test_parse_file_size_limit_and_missing(tmp_path: Path) -> None:
    big_file = tmp_path / "oversized.txt"
    big_file.write_bytes(b"a" * (1024 * 1024 + 10))
    with pytest.raises(SecurityError):
        parse_file(big_file, max_file_size_mb=1)

    with pytest.raises(IngestionError):
        parse_file(tmp_path / "nonexistent.txt")

    assert detect_file_type("unknown.bin") == FileType.OTHER


# ---------------------------------------------------------------------------
# 2. SafeWebScraper Security & Parsing Tests (100% Offline)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "javascript:alert(1)",
        "data:text/html,<h1>hi</h1>",
        "http://user:pass@example.com/secret",
        "http://localhost/admin",
        "http://api.localhost/status",
        "http://service.internal/metrics",
        "http://127.0.0.1/status",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/private",
        "http://[::1]/loopback",
    ],
)
def test_scraper_blocks_disallowed_schemes_and_private_targets(bad_url: str) -> None:
    scraper = SafeWebScraper(
        config=IngestionConfig(web_allow_private_ips=False),
        resolver=lambda host: ["93.184.216.34"],
        session=_FakeSession({}),
    )
    with pytest.raises(SecurityError):
        scraper.validate_url(bad_url)


def test_scraper_blocks_dns_resolving_to_private_ip() -> None:
    scraper = SafeWebScraper(
        config=IngestionConfig(web_allow_private_ips=False),
        resolver=lambda host: ["192.168.1.10"],
        session=_FakeSession({}),
    )
    with pytest.raises(SecurityError):
        scraper.validate_url("https://rebind.example.com/page")


def test_scraper_blocks_redirect_ssrf_to_metadata_and_loopback() -> None:
    for target in ("http://169.254.169.254/latest/meta-data/", "http://127.0.0.1/admin"):
        fake_session = _FakeSession(
            {
                "https://public.example.com/start": _FakeResponse(
                    status_code=302,
                    headers={"Location": target},
                )
            }
        )
        scraper = SafeWebScraper(
            config=IngestionConfig(web_allow_private_ips=False),
            resolver=lambda host: ["93.184.216.34"],
            session=fake_session,
        )
        with pytest.raises(SecurityError):
            scraper.fetch_and_parse("https://public.example.com/start")
        # Must never issue a GET to the private redirect target.
        assert fake_session.requested_urls == ["https://public.example.com/start"]


def test_scraper_blocks_streaming_overflow_and_handles_timeout() -> None:
    overflow_session = _FakeSession(
        {
            "https://public.example.com/large": _FakeResponse(
                status_code=200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                chunks=[b"x" * 700, b"y" * 700],
            )
        }
    )
    scraper = SafeWebScraper(
        config=IngestionConfig(web_max_bytes=1024),
        resolver=lambda host: ["93.184.216.34"],
        session=overflow_session,
    )
    with pytest.raises(SecurityError):
        scraper.fetch_and_parse("https://public.example.com/large")

    timeout_session = _FakeSession(
        {"https://public.example.com/slow": requests.Timeout("timed out")}
    )
    timeout_scraper = SafeWebScraper(
        config=IngestionConfig(web_timeout_seconds=2),
        resolver=lambda host: ["93.184.216.34"],
        session=timeout_session,
    )
    with pytest.raises(IngestionError):
        timeout_scraper.fetch_and_parse("https://public.example.com/slow")


def test_scraper_fetches_and_cleans_valid_html() -> None:
    html = (
        "<html><head><title>Foundry Docs</title></head>"
        "<body>"
        "<header>Site Header</header>"
        "<script>var secret = 123;</script>"
        "<h1>Genel Bakış</h1><p>Yerel yapay zeka çalışma zamanı.</p>"
        "<h2>Avantajlar</h2><p>Tamamen çevrimdışı ve güvenli.</p>"
        "<footer>Footer Text</footer>"
        "</body></html>"
    ).encode("utf-8")
    session = _FakeSession(
        {
            "https://docs.example.com/foundry": _FakeResponse(
                status_code=200,
                body=html,
                headers={"Content-Type": "text/html; charset=utf-8"},
            )
        }
    )
    scraper = SafeWebScraper(
        config=IngestionConfig(web_max_bytes=50_000),
        resolver=lambda host: ["93.184.216.34"],
        session=session,
    )
    page = scraper.fetch_and_parse("https://docs.example.com/foundry")
    assert page.title == "Foundry Docs"
    assert page.final_url == "https://docs.example.com/foundry"
    assert page.byte_size == len(html)
    assert page.sha256 == compute_sha256_bytes(html)
    assert "secret = 123" not in page.content
    assert "Site Header" not in page.content
    assert "Yerel yapay zeka çalışma zamanı." in page.content
    assert len(page.segments) >= 2
    assert any(seg.section_path == "Genel Bakış > Avantajlar" for seg in page.segments)


# ---------------------------------------------------------------------------
# 3. HierarchicalChunker Tests
# ---------------------------------------------------------------------------


def test_hierarchical_chunker_bounds_links_and_empty_doc() -> None:
    cfg = IngestionConfig(
        parent_chunk_chars=300,
        child_chunk_chars=100,
        child_chunk_overlap=20,
    )
    chunker = HierarchicalChunker(config=cfg)

    long_paragraph = " ".join(f"kelime{i}" for i in range(1, 120))
    parsed = ParsedDocument(
        source_path="/tmp/doc.md",
        filename="doc.md",
        file_type=FileType.MARKDOWN,
        sha256="a" * 64,
        byte_size=len(long_paragraph),
        title="Doc",
        raw_text=long_paragraph,
        segments=[
            ParsedSegment(
                content=long_paragraph,
                section_path="Bölüm 1 > Detay",
                page_number=2,
                line_start=10,
                line_end=25,
            )
        ],
    )

    parents, children = chunker.chunk_document(
        parsed,
        document_id="doc_test1",
        collection_id="default",
    )
    assert len(parents) >= 2
    assert len(children) > len(parents)

    parent_ids = {p.id for p in parents}
    for idx, parent in enumerate(parents):
        assert parent.level == ChunkLevel.PARENT
        assert parent.parent_id is None
        assert parent.chunk_index == idx
        assert len(parent.content) <= cfg.parent_chunk_chars
        assert parent.section_path == "Bölüm 1 > Detay"
        assert parent.page_number == 2

    for idx, child in enumerate(children):
        assert child.level == ChunkLevel.CHILD
        assert child.parent_id in parent_ids
        assert child.chunk_index == idx
        assert len(child.content) <= cfg.child_chunk_chars
        assert child.section_path == "Bölüm 1 > Detay"
        assert child.page_number == 2
        assert child.line_start == 10
        assert child.line_end == 25
        assert child.token_count >= 1

    # Empty / whitespace-only document yields ([], []).
    empty_doc = ParsedDocument(
        source_path="/tmp/empty.txt",
        filename="empty.txt",
        file_type=FileType.TEXT,
        sha256="b" * 64,
        byte_size=0,
        title="Empty",
        raw_text="   \n\t  ",
        segments=[ParsedSegment(content="   \n  ")],
    )
    assert chunker.chunk_document(empty_doc, "doc_empty", "default") == ([], [])


# ---------------------------------------------------------------------------
# 4. End-to-End IngestionPipeline Integration Tests
# ---------------------------------------------------------------------------


def test_pipeline_ingests_real_documents_fts_vector_and_sql(
    mock_config: AppConfig,
    mock_model_manager: FoundryModelManager,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    docs_dir = repo_root / "documents"
    assert docs_dir.is_dir()

    with DatabaseManager(mock_config.storage.db_path) as db:
        pipeline = IngestionPipeline(
            db=db,
            model_manager=mock_model_manager,
            config=IngestionConfig(
                parent_chunk_chars=600,
                child_chunk_chars=250,
                child_chunk_overlap=40,
                enable_llm_summary=True,
                enable_contextual_enrichment=False,
            ),
        )

        # First ingest: all 3 documents processed, CSV registered as SQLite table.
        res1 = pipeline.ingest_directory(docs_dir, collection_id="default")
        assert res1.processed_files == 3
        assert res1.skipped_files == 0
        assert res1.failed_files == 0
        assert res1.documents_added == 3
        assert res1.parent_chunks_added >= 3
        assert res1.child_chunks_added >= res1.parent_chunks_added
        assert res1.tabular_tables_added >= 1

        # Second ingest: SHA-256 incremental skip.
        res2 = pipeline.ingest_directory(docs_dir, collection_id="default")
        assert res2.processed_files == 0
        assert res2.skipped_files == 3
        assert res2.failed_files == 0

        # FTS5 BM25 search works on indexed child chunks.
        fts_hits = db.search_fts(
            "Barbaros Cuma",
            filters=SearchFilter(collection_id="default"),
            level=ChunkLevel.CHILD,
            top_k=5,
        )
        assert len(fts_hits) >= 1
        assert any("staj_rehberi.txt" == chunk.source_file for chunk, _ in fts_hits)

        # VectorIndex cosine search works on BLOB embeddings.
        vec_index = VectorIndex(db)
        q_vec = mock_model_manager.embed_one("Microsoft Foundry Local ONNX Runtime")
        vec_hits = vec_index.search(
            q_vec,
            filters=SearchFilter(collection_id="default"),
            top_k=5,
            min_score=-1.0,
        )
        assert len(vec_hits) >= 1
        assert any("foundry_local_info.txt" == chunk.source_file for chunk, _ in vec_hits)

        # Registered CSV table is queryable via read-only SQL.
        tables = db.list_tabular_datasets(collection_id="default")
        assert len(tables) >= 1
        csv_table = tables[0]
        rows = db.execute_readonly_sql(f"SELECT COUNT(*) AS cnt FROM {csv_table.table_name}")
        assert rows == [{"cnt": 5}]


def test_pipeline_reindex_cleans_stale_chunks_and_fts(
    tmp_path: Path,
    mock_config: AppConfig,
    mock_model_manager: FoundryModelManager,
) -> None:
    doc_file = tmp_path / "changing.txt"
    doc_file.write_text("Eski benzersiz terim: ZEPPELIN_ALPHA_999.", encoding="utf-8")

    with DatabaseManager(mock_config.storage.db_path) as db:
        pipeline = IngestionPipeline(
            db=db,
            model_manager=mock_model_manager,
            config=IngestionConfig(enable_llm_summary=False),
        )
        r1 = pipeline.ingest_file(doc_file)
        assert r1.processed_files == 1
        assert len(db.search_fts("ZEPPELIN_ALPHA_999")) == 1

        # Modify file content -> SHA-256 changes -> old chunks & FTS rows removed.
        doc_file.write_text("Yeni benzersiz terim: QUANTUM_OMEGA_777.", encoding="utf-8")
        r2 = pipeline.ingest_file(doc_file)
        assert r2.processed_files == 1
        assert db.search_fts("ZEPPELIN_ALPHA_999") == []
        assert len(db.search_fts("QUANTUM_OMEGA_777")) == 1


def test_pipeline_contextual_enrichment_and_llm_summary(
    tmp_path: Path,
    mock_config: AppConfig,
    mock_model_manager: FoundryModelManager,
) -> None:
    md_file = tmp_path / "architecture.md"
    md_file.write_text(
        "# Mimari\n"
        "Foundry Local V4 hiyerarşik parent-child parçalama ve hibrit arama kullanır.\n",
        encoding="utf-8",
    )

    with DatabaseManager(mock_config.storage.db_path) as db:
        pipeline = IngestionPipeline(
            db=db,
            model_manager=mock_model_manager,
            config=IngestionConfig(
                enable_llm_summary=True,
                enable_contextual_enrichment=True,
            ),
        )
        res = pipeline.ingest_file(md_file)
        assert res.processed_files == 1

        docs = db.list_documents(collection_id="default")
        assert len(docs) == 1
        assert docs[0].summary != ""
        assert len(docs[0].tags) >= 1

        children = db.get_chunks_by_document(docs[0].id, level=ChunkLevel.CHILD)
        assert len(children) >= 1
        assert children[0].content.startswith("[Belge: architecture.md")
        assert "raw_content" in children[0].metadata
        assert "hiyerarşik parent-child" in children[0].metadata["raw_content"]


def test_pipeline_ingest_url_skip_and_ssrf_propagation(
    mock_config: AppConfig,
    mock_model_manager: FoundryModelManager,
) -> None:
    html = b"<html><head><title>Offline Web</title></head><body><h1>Baslik</h1><p>Icerik.</p></body></html>"
    fake_session = _FakeSession(
        {
            "https://safe.example.com/article": _FakeResponse(
                status_code=200,
                body=html,
                headers={"Content-Type": "text/html"},
            )
        }
    )
    scraper = SafeWebScraper(
        config=IngestionConfig(web_allow_private_ips=False),
        resolver=lambda host: ["93.184.216.34"],
        session=fake_session,
    )

    with DatabaseManager(mock_config.storage.db_path) as db:
        pipeline = IngestionPipeline(
            db=db,
            model_manager=mock_model_manager,
            config=IngestionConfig(enable_llm_summary=False),
            scraper=scraper,
        )

        r1 = pipeline.ingest_url("https://safe.example.com/article")
        assert r1.processed_files == 1
        assert r1.documents_added == 1

        # Second call with identical content skips via SHA-256.
        r2 = pipeline.ingest_url("https://safe.example.com/article")
        assert r2.processed_files == 0
        assert r2.skipped_files == 1

        # SSRF attempt propagates SecurityError directly.
        with pytest.raises(SecurityError):
            pipeline.ingest_url("http://169.254.169.254/latest/meta-data/")


def test_pipeline_directory_error_isolation(
    tmp_path: Path,
    mock_config: AppConfig,
    mock_model_manager: FoundryModelManager,
) -> None:
    good_file = tmp_path / "good.txt"
    good_file.write_text("Sağlıklı belge içeriği burada.", encoding="utf-8")

    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    with DatabaseManager(mock_config.storage.db_path) as db:
        pipeline = IngestionPipeline(
            db=db,
            model_manager=mock_model_manager,
            config=IngestionConfig(enable_llm_summary=False),
        )
        res = pipeline.ingest_directory(tmp_path)
        assert res.processed_files == 1
        assert res.failed_files == 1
        assert len(res.errors) == 1
        assert "corrupt.json" in res.errors[0]
        assert len(db.list_documents(collection_id="default")) == 1
