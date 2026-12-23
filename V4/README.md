# Microsoft Foundry Local RAG V4.0

**Local-First, Agentic CRAG, Hybrid Retrieval & Multi-Surface AI Platform**

Microsoft Foundry Local RAG V4.0, tamamen yerel donanım (CPU, GPU, NPU) üzerinde çevrimdışı çalışabilen, bellek-duyarlı model yaşam döngüsüne, hiyerarşik Parent-Child indekslemeye, FTS5 + Vektör hibrit aramaya, Corrective RAG (CRAG) doğrulama döngüsüne, salt-okunur tablosal SQL analitiğine ve üç ayrı ürün yüzeyine (Streamlit Studio, FastAPI REST/SSE, Birleşik CLI) sahip kurumsal düzeyde bir RAG platformudur.

---

## 1. Genel Bakış & V3 -> V4 Mimari Karşılaştırma

| Özellik | V3 (Legacy) | V4.0 (Güncel Platform) |
|---|---|---|
| **Veri Şeması & Kontratlar** | Dağınık dict/tuple yapıları | Kilitli Pydantic v2 kontratları (`V4/core/schemas.py`) |
| **Konfigürasyon** | Sabit kodlanmış değişkenler | Hiyerarşik YAML + `FOUNDRY_RAG_*` env + override (`V4/config.yaml`) |
| **Model Yaşam Döngüsü** | Statik yükleme | Thread-safe `FoundryModelManager`, `low_memory_mode`, idle TTL unload, çevrimdışı `mock=True` |
| **Depolama & Arama** | JSON embedding, temel arama | SQLite WAL + FTS5 BM25 + `float32` BLOB Vektör İndeksi + TTL QueryCache |
| **Belge İşleme** | Düz parçalama | SHA-256 artımlı indeksleme, Parent-Child hiyerarşik parçalama, SSRF korumalı web kazıyıcı, CSV/XLSX SQLite kaydı |
| **Arama & Ajanik Akış** | Tek aşamalı RAG | Intent Router + Query Rewrite + Multi-Query + HyDE + RRF + Batch LLM Reranker + CRAG Retry/Abstention + Tabular SQL + CitationVerifier |
| **Ürün Yüzeyleri** | Tek Streamlit betiği | **Streamlit Studio (X-Ray)** + **FastAPI REST/SSE (`X-API-Key`)** + **Birleşik CLI (`python -m V4.cli`)** |
| **Değerlendirme & Test** | Manuel kontrol | Otomatik `RAGEvaluator` (Source Recall, Keyword Hit, LLM-as-a-Judge) + %100 çevrimdışı `pytest` paketi |

---

## 2. Mimari Akış & Dizin Yapısı

```text
+-------------------------------------------------------------------------+
|                        ÜRÜN YÜZEYLERİ (FAZ 5)                           |
|  [Streamlit Studio UI]    [FastAPI REST + SSE]     [Birleşik CLI]       |
|  V4/ui/app_streamlit.py   V4/api/server.py         V4/cli.py            |
+------------+-----------------------+-----------------------+------------+
             |                       |                       |
             v                       v                       v
+-------------------------------------------------------------------------+
|                 AJANİK ORKESTRASYON & DEĞERLENDİRME                     |
|  RAGOrchestrator (sync & stream)  |  RAGEvaluator (V4/eval/evaluator.py)|
|  IntentRouter -> QueryRewrite -> HybridRetriever -> RRF -> Reranker     |
|  -> CRAGJudge (HIGH/AMBIGUOUS/LOW + Retry/Abstain) -> CitationVerifier  |
|  -> TabularAnalyst (Salt-Okunur SELECT/WITH SQL)                        |
+------------+-----------------------------------------------+------------+
             |                                               |
             v                                               v
+--------------------------------------+  +-------------------------------+
|    BELGE İŞLEME (V4/ingestion/)      |  |    DEPOLAMA (V4/storage/)     |
|  SHA-256 Incremental Pipeline        |  |  SQLite WAL + FTS5 + BLOB     |
|  PDF/DOCX/CSV/XLSX/MD/Code/Web(SSRF) |  |  VectorIndex + QueryCache     |
|  Parent-Child Hierarchical Chunker   |  |  ChatMemoryStore + Migrator   |
+--------------------------------------+  +-------------------------------+
             |                                               |
             +-----------------------+-----------------------+
                                     v
+-------------------------------------------------------------------------+
|                   ÇEKİRDEK KATMAN (V4/core/)                            |
|  AppConfig | Schemas (Pydantic v2) | Logging & Telemetry | ModelManager |
+-------------------------------------------------------------------------+
```

### Dizin Yapısı

```text
V4/
├── config.yaml                  # Varsayılan hiyerarşik konfigürasyon
├── requirements.txt             # Python bağımlılıkları
├── README.md                    # Bu dokümantasyon
├── cli.py                       # Birleşik CLI (python -m V4.cli)
├── core/                        # Konfigürasyon, şemalar, istisnalar, loglama, model yönetimi
├── storage/                     # SQLite WAL+FTS5, vektör indeksi, önbellek, sohbet belleği, V3 göçü
├── ingestion/                   # Çoklu format ayrıştırıcılar, Parent-Child chunker, SSRF korumalı web kazıyıcı
├── retrieval/                   # Query transform (Rewrite/Multi-Query/HyDE), RRF hibrit arama, LLM reranker
├── agents/                      # Intent router, CRAG yargıcı, tablosal SQL analisti, atıf doğrulayıcı, orkestratör
├── eval/                        # Otomatik RAG değerlendirme ve benchmark çatısı
├── api/                         # X-API-Key korumalı FastAPI REST + SSE sunucusu
├── ui/                          # PipelineTrace X-Ray panelli Streamlit Studio
└── tests/                       # %100 çevrimdışı 5 fazlık pytest doğrulama paketi
```

---

## 3. Kurulum & Konfigürasyon

### Kurulum

Python **3.11+** gereklidir:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r V4/requirements.txt
```

### Hiyerarşik Konfigürasyon (`V4/config.yaml`)

Konfigürasyon öncelik sırası (düşükten yükseğe):
1. Pydantic model varsayılanları (`V4/core/config.py`)
2. YAML dosyası (`V4/config.yaml`)
3. `FOUNDRY_RAG_*` ortam değişkenleri (iç içe alanlar `__` ile ayrılır)
4. Açık CLI bayrakları veya Python `overrides` sözlüğü

Örnek ortam değişkeni geçersiz kılmaları (PowerShell):

```powershell
$env:FOUNDRY_RAG_MODELS__MOCK_MODE = "true"
$env:FOUNDRY_RAG_STORAGE__DB_PATH = "V4/data/knowledge_base_v4.db"
$env:FOUNDRY_RAG_API__API_KEY = "my-secret-local-key"
```

---

## 4. Tahribatsız V3 -> V4 Veritabanı Göçü

Mevcut V3 `knowledge_base.db` dosyası kesinlikle salt-okunur URI kipinde (`?mode=ro`) açılır ve kaynak dosyaya hiçbir değişiklik yapılmaz. İşlem idempotenttir:

```powershell
python -m V4.cli migrate --source knowledge_base.db --target V4/data/knowledge_base_v4.db --collection default
```

---

## 5. Kullanım Kılavuzları

### 5.1 Birleşik CLI (`python -m V4.cli`)

Tüm alt komutlar `--config`, `--db`, `--mock` ve `--json` bayraklarını destekler:

```powershell
# Sistem sağlığı ve donanım/model durumu
python -m V4.cli health --mock

# Dizin veya dosya indeksleme (SHA-256 artımlı)
python -m V4.cli ingest --dir documents --collection default --mock

# Senkron soru-cevap (JSON çıktı ile)
python -m V4.cli query "Final staj raporunun son teslim tarihi nedir?" --mock --json

# Canlı akışlı (streaming) soru-cevap
python -m V4.cli query "Microsoft Foundry Local hangi donanımları destekler?" --mock --stream

# Otomatik benchmark çalıştırma ve JSON rapor kaydetme
python -m V4.cli eval --collection default --mock --output V4/data/eval_report.json

# FastAPI sunucusunu başlatma
python -m V4.cli serve --host 127.0.0.1 --port 8000
```

### 5.2 FastAPI REST & SSE Sunucusu

Sunucuyu başlatın:

```powershell
python -m V4.cli serve --host 127.0.0.1 --port 8000 --api-key dev-local-key
```

`/health` dışındaki tüm endpoint'ler `X-API-Key` başlığı ile korunur (`hmac.compare_digest`):

| Metod | Endpoint | Yetki | Açıklama |
|---|---|---|---|
| `GET` | `/health` | Açık | Veritabanı bütünlüğü, donanım ve istatistikler |
| `GET` | `/models` | `X-API-Key` | LLM & Embedding model yaşam döngüsü durumu |
| `POST` | `/models/unload` | `X-API-Key` | Yüklü modelleri bellekten boşaltır |
| `GET` / `POST` | `/collections` | `X-API-Key` | Koleksiyon listeleme ve oluşturma (`201`) |
| `DELETE` | `/collections/{id}` | `X-API-Key` | Koleksiyon silme (`default` silinemez -> `400`) |
| `POST` | `/ingest` | `X-API-Key` | Dosya, dizin veya SSRF korumalı URL indeksleme |
| `POST` | `/query` | `X-API-Key` | Senkron Agentic CRAG sorgusu (`QueryResponse`) |
| `POST` | `/query/stream` | `X-API-Key` | Canlı Server-Sent Events (`text/event-stream`) akışı |
| `GET` / `POST` | `/sessions` | `X-API-Key` | Kalıcı sohbet oturumları listeleme ve oluşturma |
| `GET` | `/sessions/{id}/messages` | `X-API-Key` | Oturum mesaj geçmişini atıflarıyla getirir |
| `DELETE` | `/sessions/{id}` | `X-API-Key` | Oturumu ve mesajlarını siler |
| `POST` | `/eval/run` | `X-API-Key` | Otomatik RAG değerlendirme paketi (`EvalRunSummary`) |

### 5.3 Streamlit Studio Arayüzü

```powershell
streamlit run V4/ui/app_streamlit.py
```

Çevrimdışı test/demo için kenar çubuğundaki **"Çevrimdışı Mock Modu"** anahtarını açabilir veya başlatmadan önce `FOUNDRY_RAG_MODELS__MOCK_MODE=true` ayarlayabilirsiniz.

Stüdyo 4 ana sekme sunar:
1. **Sohbet & X-Ray Stüdyosu**: Canlı aşama göstergeli akan yanıt, doğrulanmış `[k]` atıf kartları, tablosal SQL + etkileşimli tablo görünümü ve genişletilebilir `PipelineTrace` X-Ray paneli.
2. **Bilgi Tabanı & Veri Yükleme**: Çoklu dosya yükleme (`V4/data/uploads/<collection>/`), SSRF korumalı web kazıma, tek tıkla tahribatsız V3 -> V4 göç ve indeksli belge/tablo listesi.
3. **Analitik & Sistem Sağlığı**: Koleksiyon istatistikleri, dosya türü grafiği, SQLite bütünlük denetimi ve donanım/model durumu.
4. **Sistem Değerlendirme (Benchmark)**: Tek tıkla `RAGEvaluator` çalıştırma, KPI kartları ve JSON rapor indirme.

---

## 6. %100 Çevrimdışı Test & Değerlendirme Rehberi

Tüm 5 fazın birim ve entegrasyon testleri internet bağlantısı veya çalışan Foundry Local servisi olmadan saniyeler içinde çalışır:

```powershell
.\.venv\Scripts\python.exe -m pytest V4/tests/ -v
```

### Canlı Foundry Local Moduna Geçiş

Gerçek yerel modellerle (`phi-4-mini` + `qwen3-embedding-0.6b`) çalışmak için:
1. Microsoft Foundry Local çalışma zamanının kurulu olduğundan emin olun.
2. `V4/config.yaml` içinde `models.mock_mode: false` bırakın (veya `--mock` bayrağını kullanmayın).
3. Düşük RAM'li cihazlarda `models.low_memory_mode: true` ayarı LLM ve Embedding modellerinin birbirini otomatik boşaltarak belleği korumasını sağlar.
