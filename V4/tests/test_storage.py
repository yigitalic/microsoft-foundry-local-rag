"""Comprehensive offline unit and integration tests for the V4.0 storage layer."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from V4.core import (
    AppConfig,
    ChatRole,
    ChunkLevel,
    ChunkRecord,
    Citation,
    DocumentRecord,
    FileType,
    FoundryModelManager,
    IntentType,
    MigrationError,
    PipelineTrace,
    QueryResponse,
    SearchFilter,
    StorageError,
    TabularDatasetRecord,
)
from V4.storage import (
    ChatMemoryStore,
    DatabaseManager,
    LegacyV3Migrator,
    QueryCache,
    VectorIndex,
    deserialize_vector,
    migrate_v3_to_v4,
    serialize_vector,
)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _make_doc(
    doc_id: str = "doc_1",
    collection_id: str = "default",
    source_path: str = "docs/rehber.txt",
    filename: str = "rehber.txt",
    file_type: FileType = FileType.TEXT,
    sha256: str = "abc123",
    tags: list[str] | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        id=doc_id,
        collection_id=collection_id,
        source_path=source_path,
        filename=filename,
        file_type=file_type,
        sha256=sha256,
        byte_size=256,
        title=filename,
        summary="Örnek özet",
        tags=tags if tags is not None else ["staj", "rehber"],
        metadata={"author": "test"},
    )


def _make_query_response(answer: str = "Örnek yanıt", query: str = "test") -> QueryResponse:
    return QueryResponse(
        answer=answer,
        intent=IntentType.RAG_QA,
        citations=[
            Citation(
                index=1,
                chunk_id="c1",
                document_id="doc_1",
                source_file="rehber.txt",
                snippet="örnek alıntı",
                score=0.92,
            )
        ],
        trace=PipelineTrace(trace_id="trace_1", query=query),
    )


# ---------------------------------------------------------------------------
# 1. Schema, WAL Mode, Foreign Keys & Integrity
# ---------------------------------------------------------------------------


def test_schema_wal_integrity_and_default_collection(mock_config: AppConfig) -> None:
    db = DatabaseManager(mock_config.storage)
    integrity = db.check_integrity()

    assert integrity["ok"] is True
    assert integrity["wal_mode"] is True
    assert integrity["fts5_enabled"] is True
    assert isinstance(integrity["sqlite_version"], str)

    with db._connect(readonly=True) as conn:
        fk_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert int(fk_enabled) == 1

    # Idempotent re-initialization
    db.init_schema()
    default_col = db.get_collection("default")
    assert default_col is not None
    assert default_col.id == "default"
    assert default_col.name == "default"
    assert default_col.document_count == 0
    assert default_col.chunk_count == 0


def test_in_memory_database_supported() -> None:
    with DatabaseManager(":memory:") as db:
        assert db.get_collection("default") is not None
        integrity = db.check_integrity()
        assert integrity["ok"] is True
        assert integrity["fts5_enabled"] is True


# ---------------------------------------------------------------------------
# 2. Collections CRUD & Cascade Deletion
# ---------------------------------------------------------------------------


def test_collection_crud_and_cascade(mock_config: AppConfig) -> None:
    db = DatabaseManager(mock_config.storage)
    cache = QueryCache(db)

    col = db.create_collection(name="Arge", description="AR-GE belgeleri", collection_id="arge")
    assert col.id == "arge"
    assert col.name == "Arge"

    with pytest.raises(StorageError):
        db.create_collection(name="Arge")
    with pytest.raises(StorageError):
        db.create_collection(name="Başka", collection_id="arge")
    with pytest.raises(StorageError):
        db.delete_collection("default")

    doc = _make_doc(doc_id="d_arge", collection_id="arge", sha256="sha_arge")
    db.upsert_document(doc)
    chunk = ChunkRecord(
        id="c_arge_1",
        document_id="d_arge",
        collection_id="arge",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        content="Kuantum hesaplama notları",
        source_file="rehber.txt",
        file_type=FileType.TEXT,
    )
    db.insert_chunks([chunk])
    db.register_tabular_dataset(
        TabularDatasetRecord(
            id="tab_arge",
            document_id="d_arge",
            collection_id="arge",
            table_name="arge_metrics",
            source_file="metrics.csv",
            columns=["name", "score"],
            column_types={"name": "text", "score": "real"},
        ),
        rows=[{"name": "alpha", "score": 9.5}],
    )
    cache_key = cache.make_key("kuantum", collection_id="arge")
    cache.set(cache_key, "arge", "kuantum", _make_query_response())

    fetched = db.get_collection("arge")
    assert fetched is not None
    assert fetched.document_count == 1
    assert fetched.chunk_count == 1
    assert len(db.list_collections()) == 2

    assert db.delete_collection("arge") is True
    assert db.delete_collection("arge") is False
    assert db.get_collection("arge") is None
    assert db.get_document("d_arge") is None
    assert db.get_chunk("c_arge_1") is None
    assert db.get_tabular_dataset("arge_metrics") is None

    # Verify FTS5, physical tabular table, and cache were atomically purged
    with db._connect(readonly=True) as conn:
        fts_cnt = conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE collection_id = 'arge'"
        ).fetchone()[0]
        tbl_exists = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='arge_metrics'"
        ).fetchone()[0]
        cache_cnt = conn.execute(
            "SELECT COUNT(*) FROM query_cache WHERE collection_id = 'arge'"
        ).fetchone()[0]
        assert fts_cnt == 0
        assert tbl_exists == 0
        assert cache_cnt == 0


# ---------------------------------------------------------------------------
# 3. Documents CRUD & Collection Version Bumping
# ---------------------------------------------------------------------------


def test_document_crud_filters_and_versioning(mock_config: AppConfig) -> None:
    db = DatabaseManager(mock_config.storage)
    v0 = db.get_collection_version("default")

    with pytest.raises(StorageError):
        db.upsert_document(_make_doc(collection_id="nonexistent"))

    d1 = _make_doc(
        doc_id="d1",
        source_path="docs/a.txt",
        filename="a.txt",
        file_type=FileType.TEXT,
        sha256="sha_a",
    )
    d2 = _make_doc(
        doc_id="d2",
        source_path="docs/b.pdf",
        filename="b.pdf",
        file_type=FileType.PDF,
        sha256="sha_b",
    )
    saved1 = db.upsert_document(d1)
    assert saved1.file_type is FileType.TEXT
    v1 = db.get_collection_version("default")
    assert v1 == v0 + 1

    db.upsert_document(d2)
    assert db.find_document_by_source("default", "docs/a.txt") is not None
    assert db.find_document_by_sha256("default", "sha_b") is not None

    pdf_docs = db.list_documents(collection_id="default", file_types=[FileType.PDF])
    assert [d.id for d in pdf_docs] == ["d2"]

    # Update document in-place without losing chunks
    db.insert_chunks(
        [
            ChunkRecord(
                id="c_keep",
                document_id="d1",
                collection_id="default",
                level=ChunkLevel.CHILD,
                chunk_index=0,
                content="Korunacak metin",
                source_file="a.txt",
                file_type=FileType.TEXT,
            )
        ]
    )
    d1_updated = d1.model_copy(update={"summary": "Güncellenmiş özet"})
    db.upsert_document(d1_updated)
    assert db.get_document("d1").summary == "Güncellenmiş özet"
    assert db.get_chunk("c_keep") is not None

    v_before_del = db.get_collection_version("default")
    assert db.delete_document("d1") is True
    assert db.delete_document("d1") is False
    assert db.get_collection_version("default") == v_before_del + 1
    assert db.get_document("d1") is None


# ---------------------------------------------------------------------------
# 4. Parent-Child Chunks, Neighbors & FTS5 BM25 Search
# ---------------------------------------------------------------------------


def test_chunks_neighbors_and_fts5_search(mock_config: AppConfig) -> None:
    db = DatabaseManager(mock_config.storage)
    db.upsert_document(
        _make_doc(
            doc_id="doc_tr",
            source_path="docs/staj.md",
            filename="staj.md",
            file_type=FileType.MARKDOWN,
            sha256="sha_tr",
            tags=["Microsoft", "Staj"],
        )
    )
    db.upsert_document(
        _make_doc(
            doc_id="doc_py",
            source_path="src/app.py",
            filename="app.py",
            file_type=FileType.PYTHON,
            sha256="sha_py",
            tags=["Python", "Backend"],
        )
    )

    p1 = ChunkRecord(
        id="p1",
        document_id="doc_tr",
        collection_id="default",
        level=ChunkLevel.PARENT,
        chunk_index=0,
        content="Barbaros Bulvarı ofisinde gerçekleştirilen yaz stajı rehberi.",
        source_file="staj.md",
        file_type=FileType.MARKDOWN,
    )
    children = [
        ChunkRecord(
            id="c0",
            document_id="doc_tr",
            collection_id="default",
            parent_id="p1",
            level=ChunkLevel.CHILD,
            chunk_index=0,
            content="Giriş bölümü: stajyerler ilk gün oryantasyona katılır.",
            source_file="staj.md",
            file_type=FileType.MARKDOWN,
        ),
        ChunkRecord(
            id="c1",
            document_id="doc_tr",
            collection_id="default",
            parent_id="p1",
            level=ChunkLevel.CHILD,
            chunk_index=1,
            content="Barbaros ofisinde çalışma saatleri ve öğle yemeği kuralları.",
            source_file="staj.md",
            file_type=FileType.MARKDOWN,
        ),
        ChunkRecord(
            id="c2",
            document_id="doc_tr",
            collection_id="default",
            parent_id="p1",
            level=ChunkLevel.CHILD,
            chunk_index=2,
            content="Haftalık rapor teslimi her Cuma saat 17:00'ye kadar yapılır.",
            source_file="staj.md",
            file_type=FileType.MARKDOWN,
        ),
        ChunkRecord(
            id="c_py",
            document_id="doc_py",
            collection_id="default",
            level=ChunkLevel.CHILD,
            chunk_index=0,
            content="def calculate_barbaros_metric(): return 42",
            source_file="app.py",
            file_type=FileType.PYTHON,
        ),
    ]
    assert db.insert_chunks([p1] + children) == 5

    # Enum preservation & ordering
    fetched = db.get_chunks_by_document("doc_tr", level=ChunkLevel.CHILD)
    assert [c.id for c in fetched] == ["c0", "c1", "c2"]
    assert all(c.level is ChunkLevel.CHILD for c in fetched)
    assert all(c.file_type is FileType.MARKDOWN for c in fetched)

    # Neighbor window
    neighbors = db.get_neighbor_chunks(children[1], window=1)
    assert [n.id for n in neighbors] == ["c0", "c1", "c2"]

    # FTS5 BM25 search with Turkish characters
    hits = db.search_fts("öğle yemeği Barbaros", level=ChunkLevel.CHILD, top_k=5)
    assert len(hits) >= 1
    assert hits[0][0].id == "c1"
    assert all(score > 0.0 for _, score in hits)
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)

    # Dangerous FTS5 syntax characters must never raise
    tricky = db.search_fts('foo:bar? (Barbaros)* "alinti" AND NOT NEAR -test')
    assert len(tricky) >= 1
    assert db.search_fts("   ??? ::: ***   ") == []

    # Filters: file_types, source_files, case-insensitive tags
    py_only = db.search_fts(
        "Barbaros",
        filters=SearchFilter(file_types=[FileType.PYTHON]),
    )
    assert [c.id for c, _ in py_only] == ["c_py"]

    src_only = db.search_fts(
        "Barbaros",
        filters=SearchFilter(source_files=["staj.md"]),
    )
    assert [c.id for c, _ in src_only] == ["c1"]

    tag_only = db.search_fts(
        "Barbaros",
        filters=SearchFilter(tags=["microsoft"]),
    )
    assert [c.id for c, _ in tag_only] == ["c1"]

    # Deleting document leaves zero orphan FTS5 records
    assert db.delete_document("doc_tr") is True
    with db._connect(readonly=True) as conn:
        orphans = conn.execute(
            "SELECT COUNT(*) FROM chunks_fts WHERE chunk_id IN ('p1', 'c0', 'c1', 'c2')"
        ).fetchone()[0]
        assert orphans == 0
    assert db.search_fts("oryantasyona") == []


# ---------------------------------------------------------------------------
# 5. VectorIndex & BLOB Serialization
# ---------------------------------------------------------------------------


def test_vector_serialization_and_search(
    mock_config: AppConfig,
    mock_model_manager: FoundryModelManager,
) -> None:
    raw = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    blob = serialize_vector(raw)
    restored = deserialize_vector(blob, expected_dim=3)
    assert restored.dtype == np.float32
    assert np.isclose(np.linalg.norm(restored), 1.0, atol=1e-6)
    assert np.allclose(restored, np.array([0.6, 0.8, 0.0], dtype=np.float32))

    # Error cases
    with pytest.raises(StorageError):
        serialize_vector(np.array([], dtype=np.float32))
    with pytest.raises(StorageError):
        serialize_vector(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(StorageError):
        serialize_vector(np.array([1.0, np.nan], dtype=np.float32))
    with pytest.raises(StorageError):
        deserialize_vector(b"123")
    with pytest.raises(StorageError):
        deserialize_vector(blob, expected_dim=5)

    db = DatabaseManager(mock_config.storage)
    vindex = VectorIndex(db)

    # Empty index returns []
    q_vec = mock_model_manager.embed(["Foundry Local mimarisi"])[0]
    assert vindex.search(q_vec) == []

    db.upsert_document(
        _make_doc(doc_id="d_vec", source_path="docs/v.txt", filename="v.txt", sha256="sha_v", tags=["AI"])
    )
    texts = [
        "Microsoft Foundry Local yerel LLM çalışma zamanı ve offline mimarisi.",
        "Yaz stajı yemek kartı ve servis güzergahları hakkında duyuru.",
        "Uyumsuz boyutlu vektör testi.",
    ]
    embs = mock_model_manager.embed(texts[:2])
    chunks = [
        ChunkRecord(
            id="vc1",
            document_id="d_vec",
            collection_id="default",
            level=ChunkLevel.CHILD,
            chunk_index=0,
            content=texts[0],
            source_file="v.txt",
            file_type=FileType.TEXT,
        ),
        ChunkRecord(
            id="vc2",
            document_id="d_vec",
            collection_id="default",
            level=ChunkLevel.CHILD,
            chunk_index=1,
            content=texts[1],
            source_file="v.txt",
            file_type=FileType.TEXT,
        ),
        ChunkRecord(
            id="vc_bad_dim",
            document_id="d_vec",
            collection_id="default",
            level=ChunkLevel.CHILD,
            chunk_index=2,
            content=texts[2],
            source_file="v.txt",
            file_type=FileType.TEXT,
        ),
    ]
    db.insert_chunks(
        chunks,
        embeddings={
            "vc1": embs[0],
            "vc2": embs[1],
            "vc_bad_dim": np.ones(8, dtype=np.float32),  # Mismatched dim (8 vs 128)
        },
    )

    results = vindex.search(
        q_vec,
        filters=SearchFilter(collection_id="default", tags=["ai"]),
        top_k=5,
        min_score=-1.0,
    )
    # Dimension-mismatched chunk is skipped safely, top match is vc1
    assert [c.id for c, _ in results] == ["vc1", "vc2"]
    assert results[0][1] > results[1][1]


# ---------------------------------------------------------------------------
# 6. QueryCache (Hit/Miss, TTL, Version Invalidation, LRU)
# ---------------------------------------------------------------------------


def test_query_cache_lifecycle_ttl_version_and_lru(mock_config: AppConfig) -> None:
    db = DatabaseManager(mock_config.storage)
    cache = QueryCache(db, ttl_seconds=60, max_entries=2)

    k1 = cache.make_key("  Merhaba   Dünya ", collection_id="default")
    k1_same = cache.make_key("merhaba dünya", collection_id="default")
    k_filtered = cache.make_key(
        "merhaba dünya",
        collection_id="default",
        filters=SearchFilter(file_types=[FileType.PDF]),
    )
    k_extra = cache.make_key("merhaba dünya", collection_id="default", extra={"top_k": 8})
    assert k1 == k1_same
    assert k1 != k_filtered
    assert k1 != k_extra

    resp1 = _make_query_response(answer="Yanıt 1", query="merhaba dünya")
    assert cache.get(k1, "default", now=1000.0) is None

    cache.set(k1, "default", "merhaba dünya", resp1, now=1000.0)
    hit = cache.get(k1, "default", now=1030.0)
    assert hit is not None
    assert hit.answer == "Yanıt 1"
    assert hit.intent is IntentType.RAG_QA

    # Deterministic TTL expiry
    assert cache.get(k1, "default", now=1061.0) is None

    # Collection version bump invalidates cached response automatically
    cache.set(k1, "default", "merhaba dünya", resp1, now=2000.0)
    db.bump_collection_version("default")
    assert cache.get(k1, "default", now=2010.0) is None

    # LRU eviction with max_entries=2
    ka = cache.make_key("sorgu a")
    kb = cache.make_key("sorgu b")
    kc = cache.make_key("sorgu c")
    cache.set(ka, "default", "sorgu a", _make_query_response("A"), now=3000.0)
    cache.set(kb, "default", "sorgu b", _make_query_response("B"), now=3001.0)
    # Touch ka so kb becomes least recently used
    assert cache.get(ka, "default", now=3002.0) is not None
    cache.set(kc, "default", "sorgu c", _make_query_response("C"), now=3003.0)

    assert cache.get(ka, "default", now=3004.0) is not None
    assert cache.get(kc, "default", now=3004.0) is not None
    assert cache.get(kb, "default", now=3004.0) is None

    assert cache.clear() == 2


# ---------------------------------------------------------------------------
# 7. ChatMemoryStore
# ---------------------------------------------------------------------------


def test_chat_memory_store_sessions_messages_and_citations(
    mock_config: AppConfig,
) -> None:
    db = DatabaseManager(mock_config.storage)
    memory = ChatMemoryStore(db)

    sess = memory.create_session(title="İlk Sohbet", session_id="s_test")
    assert sess.id == "s_test"
    assert sess.message_count == 0

    with pytest.raises(StorageError):
        memory.add_message("nonexistent", ChatRole.USER, "Selam")

    cit = Citation(
        index=1,
        chunk_id="c1",
        document_id="d1",
        source_file="rehber.txt",
        page_number=2,
        snippet="Staj 6 hafta sürer.",
        score=0.88,
    )
    m1 = memory.add_message("s_test", ChatRole.USER, "Staj kaç hafta?")
    m2 = memory.add_message(
        "s_test",
        ChatRole.ASSISTANT,
        "Staj 6 hafta sürer [1].",
        citations=[cit],
        trace_id="tr_1",
    )
    m3 = memory.add_message("s_test", ChatRole.USER, "Teşekkürler")
    m4 = memory.add_message("s_test", ChatRole.ASSISTANT, "Rica ederim.")

    assert m1.role is ChatRole.USER
    assert m2.citations[0].source_file == "rehber.txt"

    # limit returns the MOST RECENT N messages in chronological order
    recent_two = memory.get_messages("s_test", limit=2)
    assert [m.id for m in recent_two] == [m3.id, m4.id]
    assert [m.content for m in recent_two] == ["Teşekkürler", "Rica ederim."]

    history = memory.get_recent_history_dicts("s_test", max_turns=1)
    assert history == [
        {"role": "user", "content": "Teşekkürler"},
        {"role": "assistant", "content": "Rica ederim."},
    ]

    assert memory.rename_session("s_test", "Güncel Başlık") is True
    updated = memory.get_session("s_test")
    assert updated is not None
    assert updated.title == "Güncel Başlık"
    assert updated.message_count == 4

    assert memory.delete_session("s_test") is True
    assert memory.get_session("s_test") is None
    assert memory.get_messages("s_test") == []


# ---------------------------------------------------------------------------
# 8. Tabular Datasets & Read-Only SQL Security
# ---------------------------------------------------------------------------


def test_tabular_registration_and_readonly_sql_security(mock_config: AppConfig) -> None:
    db = DatabaseManager(mock_config.storage)
    db.upsert_document(
        _make_doc(
            doc_id="d_csv",
            source_path="data/staj.csv",
            filename="staj.csv",
            file_type=FileType.CSV,
            sha256="sha_csv",
        )
    )

    rec = TabularDatasetRecord(
        id="tab_1",
        document_id="d_csv",
        collection_id="default",
        table_name="staj_takvimi",
        source_file="staj.csv",
        columns=["stajyer", "hafta", "puan"],
        column_types={"stajyer": "text", "hafta": "integer", "puan": "real"},
    )
    saved = db.register_tabular_dataset(
        rec,
        rows=[
            {"stajyer": "Can Yıldız", "hafta": 3, "puan": 95.5},
            {"stajyer": "Ayşe Kaya", "hafta": 4, "puan": 98.0},
        ],
    )
    assert saved.row_count == 2
    assert db.get_tabular_dataset("staj_takvimi") is not None
    assert len(db.list_tabular_datasets("default")) == 1

    # Valid SELECT and WITH ... SELECT
    rows = db.execute_readonly_sql(
        "SELECT stajyer, puan FROM staj_takvimi WHERE hafta >= 3 ORDER BY puan DESC;"
    )
    assert len(rows) == 2
    assert rows[0]["stajyer"] == "Ayşe Kaya"

    cte_rows = db.execute_readonly_sql(
        "WITH top_s AS (SELECT stajyer FROM staj_takvimi WHERE puan > 96) SELECT * FROM top_s"
    )
    assert cte_rows == [{"stajyer": "Ayşe Kaya"}]

    # Invalid / reserved table names
    with pytest.raises(StorageError):
        db.register_tabular_dataset(
            rec.model_copy(update={"table_name": "documents"}), rows=[]
        )
    with pytest.raises(StorageError):
        db.register_tabular_dataset(
            rec.model_copy(update={"table_name": "bad; DROP TABLE chunks"}), rows=[]
        )

    # Blocked mutating / injection SQL statements
    forbidden_queries = [
        "DROP TABLE staj_takvimi",
        "DELETE FROM staj_takvimi",
        "INSERT INTO staj_takvimi VALUES ('x', 1, 1.0)",
        "UPDATE staj_takvimi SET puan = 0",
        "PRAGMA table_info(staj_takvimi)",
        "SELECT * FROM staj_takvimi; DROP TABLE staj_takvimi",
        "SELECT * FROM staj_takvimi -- comment",
    ]
    for bad_sql in forbidden_queries:
        with pytest.raises(StorageError):
            db.execute_readonly_sql(bad_sql)


# ---------------------------------------------------------------------------
# 9. Non-Destructive & Idempotent V3 -> V4 Migration
# ---------------------------------------------------------------------------


def test_synthetic_v3_migration_edge_cases(tmp_path: Path) -> None:
    legacy_path = tmp_path / "synthetic_v3.db"
    conn = sqlite3.connect(legacy_path)
    conn.executescript(
        """
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            content TEXT,
            embedding TEXT,
            file_type TEXT,
            source_file TEXT,
            summary TEXT,
            tags TEXT,
            parent_id INTEGER,
            is_parent INTEGER DEFAULT 0
        );
        """
    )
    conn.execute(
        """
        INSERT INTO documents (id, title, content, embedding, file_type, source_file, summary, tags, parent_id, is_parent)
        VALUES
            (1, 'rapor.xlsx - Parent 1', 'Excel ana içerik', NULL, 'excel', 'rapor.xlsx', 'Özet', 'finans, bütçe', NULL, 1),
            (2, 'rapor.xlsx - Child 1', 'Yetim çocuk içerik', '[0.1, 0.2, 0.3, 0.4]', 'excel', 'rapor.xlsx', '', 'finans', 999, 0),
            (3, 'rapor.xlsx - Child 2', 'Bozuk embedding çocuk', '{invalid json', 'excel', 'rapor.xlsx', '', '', 1, 0)
        """
    )
    conn.commit()
    conn.close()

    target_path = tmp_path / "target_v4.db"
    report = migrate_v3_to_v4(legacy_path, target_path)

    assert report.documents_migrated == 1
    assert report.parents_migrated == 1
    assert report.children_migrated == 2
    assert report.sessions_migrated == 0
    assert report.messages_migrated == 0
    # Warnings for orphan parent_id=999, corrupted JSON embedding, and missing chat_sessions
    assert len(report.warnings) >= 3

    target_db = DatabaseManager(target_path)
    docs = target_db.list_documents("default")
    assert len(docs) == 1
    assert docs[0].file_type is FileType.XLSX
    assert docs[0].tags == ["finans", "bütçe"]

    # Missing source file raises MigrationError
    with pytest.raises(MigrationError):
        migrate_v3_to_v4(tmp_path / "missing.db", target_path)


def test_real_legacy_knowledge_base_migration_nondestructive_and_idempotent(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    legacy_db_path = repo_root / "knowledge_base.db"
    if not legacy_db_path.is_file():
        pytest.skip("Root knowledge_base.db not present in workspace.")

    before_sha = _sha256_file(legacy_db_path)
    before_size = legacy_db_path.stat().st_size

    target_db_path = tmp_path / "migrated_v4.db"
    migrator = LegacyV3Migrator(legacy_db_path, target_db_path)
    report_first = migrator.migrate(collection_id="default")

    # Source legacy DB must be completely untouched
    after_sha = _sha256_file(legacy_db_path)
    after_size = legacy_db_path.stat().st_size
    assert after_sha == before_sha
    assert after_size == before_size

    # Verify exact V3 migration counts
    assert report_first.documents_migrated == 3
    assert report_first.parents_migrated == 13
    assert report_first.children_migrated == 20
    assert report_first.sessions_migrated == 1
    assert report_first.messages_migrated == 4
    assert report_first.duration_ms >= 0.0

    # Verify FTS5 BM25 search on migrated V4 DB
    v4_db = DatabaseManager(target_db_path)
    fts_hits = v4_db.search_fts("Foundry Local", level=ChunkLevel.CHILD, top_k=5)
    assert len(fts_hits) >= 1
    assert fts_hits[0][1] > 0.0

    # Verify 1024-dim VectorIndex search on migrated V4 DB
    vindex = VectorIndex(v4_db)
    chunks_with_emb = v4_db.get_chunks_with_embeddings(level=ChunkLevel.CHILD)
    assert len(chunks_with_emb) == 20
    assert all(dim == 1024 for _, _, dim in chunks_with_emb)

    sample_vec = deserialize_vector(chunks_with_emb[0][1], expected_dim=1024)
    vec_hits = vindex.search(sample_vec, top_k=5, min_score=0.5)
    assert len(vec_hits) >= 1
    assert vec_hits[0][0].id == chunks_with_emb[0][0].id
    assert np.isclose(vec_hits[0][1], 1.0, atol=1e-5)

    # Second run must be completely idempotent
    stats_before = v4_db.get_stats("default")
    report_second = migrator.migrate(collection_id="default")
    stats_after = v4_db.get_stats("default")

    assert report_second.documents_migrated == 0
    assert report_second.parents_migrated == 0
    assert report_second.children_migrated == 0
    assert report_second.sessions_migrated == 0
    assert report_second.messages_migrated == 0
    assert stats_after == stats_before
