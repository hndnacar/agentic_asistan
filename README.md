<div align="center">

# Kurumsal Agentic Asistan

**MCP Sunucuları · LangGraph Çoklu Ajan Mimarisi · FAISS RAG · Human-in-the-Loop · Langfuse Gözlemlenebilirlik**

[![CI](https://github.com/hndnacar/agentic_asistan/actions/workflows/ci.yml/badge.svg)](https://github.com/hndnacar/agentic_asistan/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastMCP](https://img.shields.io/badge/MCP-FastMCP%20Streamable%20HTTP-0F766E)](https://modelcontextprotocol.io/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Langfuse](https://img.shields.io/badge/Observability-Langfuse-6366F1)](https://langfuse.com/)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

*Kurumsal **Envanter/Depo** ve **İnsan Kaynakları (İK)** süreçlerini JWT/RBAC yetkilendirmesi, insan onayı (Human-in-the-Loop), konuşma hafızası ve uçtan uca izlenebilirlikle yöneten üretime hazır agentic yapay zekâ platformu.*

</div>

---

## İçindekiler

- [Proje Özeti ve Öne Çıkan Özellikler](#proje-özeti-ve-öne-çıkan-özellikler)
- [Ekran Görüntüleri](#ekran-görüntüleri)
- [Uçtan Uca Mimari](#uçtan-uca-mimari)
- [MCP ve RAG Araç Kataloğu](#mcp-ve-rag-araç-kataloğu)
- [Teknoloji Yığını](#teknoloji-yığını)
- [Proje Yapısı](#proje-yapısı)
- [Hızlı Başlangıç ve Kurulum](#hızlı-başlangıç-ve-kurulum)
- [Kullanım Rehberi](#kullanım-rehberi)
- [Testler, Kalite ve CI/CD](#testler-kalite-ve-cicd)
- [Değerlendirme (40 Soruluk Benchmark)](#değerlendirme-40-soruluk-benchmark)
- [Bilinen Sınırlamalar ve Geliştirme Yol Haritası](#bilinen-sınırlamalar-ve-geliştirme-yol-haritası)

---

## Proje Özeti ve Öne Çıkan Özellikler

**Kurumsal Agentic Asistan**, Python 3.11+ üzerinde kurumsal operasyonları güvenli, denetlenebilir ve gözlemlenebilir biçimde otomatikleştiren üç aşamalı bir sistemdir:

| Faz | Kapsam | Temel Bileşenler |
| --- | --- | --- |
| **Faz 1 — MCP Sunucuları & Veri Katmanı** | Envanter ve İK servislerinin standart MCP protokolüyle sunulması | Resmi Python MCP SDK (**FastMCP** Streamable HTTP), SQLite veritabanları, deterministik kurgusal seed betikleri (**240 ürün** + **25 çalışan**), **JWT / Bearer** doğrulaması ve **`yetkili` rol (RBAC)** denetimi |
| **Faz 2 — LangGraph Agent, RAG & API** | Çoklu ajan orkestrasyonu, güvenli yazma onayı ve istemci arayüzleri | **Supervisor / Router** + 3 uzman ajan (`envanter`, `ik`, `genel`), `langchain-mcp-adapters`, **FAISS + Ollama Embeddings** (`politika_ara`), **en fazla 2 yeniden deneme + geri dönüş düğümü**, yazma araçları öncesi **Human-in-the-Loop (`interrupt`)**, SQLite **checkpointer**, `config.yaml` ile **Ollama / Gemini** geçişi, **FastAPI**, **Web Sohbet UI** ve **CLI** |
| **Faz 3 — Gözlemlenebilirlik, Eval & CI/CD** | İzlenebilirlik, kalite ölçümü ve sürekli entegrasyon | `session_id` bazlı **Langfuse** `CallbackHandler` trace gruplama (otomatik Cloud / yerel Docker seçimi), zor/belirsiz edge-case'leri içeren **40 soruluk benchmark** (`eval/dataset.json` + `eval/run_eval.py` -> `eval/sonuclar.md`) ve **GitHub Actions** CI/CD (`ruff` + `pytest` + Docker Compose build) |

> **Veri Gizliliği:** Depodaki tüm ürün, çalışan ve kurumsal İK politikası kayıtları **%100 kurgusal/sentetiktir** (*Anadolu Kuzey Teknoloji A.Ş.*); hiçbir gerçek şirket veya kişisel veri içermez.

---

## Ekran Görüntüleri

Aşağıdaki görüntüler doğrudan Docker Compose ile çalışan canlı sistemden (`Ollama llama3.2:latest` + `Envanter/İK MCP` + yerel `Langfuse`) yakalanmıştır.

### 1. Web Sohbet Arayüzü — Karşılama Ekranı ve Rol Seçimi
Sol üstte **JWT rol seçici** (`standart` / `yetkili`), canlı servis/model durumu, otomatik `session_id` rozeti ve tek tıkla denenebilen hızlı başlangıç istemleri yer alır.

![Web Sohbet Arayüzü Karşılama Ekranı](docs/screenshots/01_web_ui_ana_ekran.png)

### 2. Envanter Sorgulama — Canlı MCP Araç Çağrısı ve Ajan Etiketleri
Supervisor yönlendiricisi mesajı **Envanter Ajanı**na iletir; ajan JWT ile **Envanter MCP** sunucusundaki `stok_sorgula` aracını çağırır ve yanıtın altında aktif ajan ile kullanılan araç rozetlerini (`Agent: envanter`, `Tool: stok_sorgula`) şeffaf biçimde gösterir.

![Envanter Sorgulama ve MCP Araç Çağrısı](docs/screenshots/02_envanter_sorgu.png)

### 3. Human-in-the-Loop (İnsan Onayı) — Güvenli Yazma Akışı
`stok_hareketi_ekle` veya `izin_talebi_olustur` gibi veritabanını değiştiren bir işlem talep edildiğinde LangGraph grafiği `interrupt` düğümünde duraklatılır; çağrılacak araç ve argümanları kullanıcıya sunularak **Onayla / Reddet** kararı beklenir.

![Human-in-the-Loop Yazma Onayı](docs/screenshots/03_hitl_yazma_onayi.png)

### 4. Langfuse Gözlemlenebilirlik — `session_id` Bazlı Oturum İzleme
Her sohbet oturumu kendi `session_id` kimliği altında gruplanır; yönlendirme, ajan kararları, MCP/RAG araç çağrıları, gecikme süreleri ve token kullanımı uçtan uca izlenir.

![Langfuse Oturum İzleme Ekranı](docs/screenshots/04_langfuse_sessions.png)

---

## Uçtan Uca Mimari

### Sistem Mimarisi

```mermaid
flowchart LR
    subgraph Istemciler["İstemci Katmanı"]
        WEB["Web Sohbet Arayüzü (http://localhost:8000/)"]
        CLI["CLI İstemcisi (agents/cli.py, 180s timeout)"]
        INSP["MCP Inspector (:6274)"]
    end

    subgraph AgentKatmani["Agent ve API Katmanı (FastAPI :8000)"]
        API["FastAPI /chat & /health"]
        GRAPH["LangGraph Supervisor + 3 Uzman Ajan"]
        CKPT[("SQLite Checkpointer (checkpoints.db)")]
        RAG["FAISS RAG (politika_ara + docs/)"]
        API --> GRAPH
        GRAPH <--> CKPT
        GRAPH --> RAG
    end

    subgraph LLMKatmani["LLM ve Embedding Sağlayıcıları (config.yaml)"]
        OLLAMA["Yerel Ollama (host.docker.internal:11434)"]
        GEMINI["Gemini API (GEMINI_API_KEY)"]
    end

    subgraph MCPKatmani["MCP Sunucuları (FastMCP + JWT/RBAC)"]
        ENV_MCP["Envanter MCP (:8001/mcp)"]
        ENV_DB[("SQLite envanter.db (240 kayıt)")]
        IK_MCP["İK MCP (:8002/mcp)"]
        IK_DB[("SQLite ik.db (25 çalışan)")]
        ENV_MCP <--> ENV_DB
        IK_MCP <--> IK_DB
    end

    subgraph Gozlem["Gözlemlenebilirlik ve Eval"]
        LF["Langfuse (:3000 veya Cloud, session_id gruplama)"]
        LF_DB[("PostgreSQL 15-alpine")]
        EVAL["40 Soruluk Benchmark (eval/run_eval.py -> eval/sonuclar.md)"]
        LF <--> LF_DB
        EVAL --> GRAPH
        EVAL -.->|"Traces (session_id)"| LF
    end

    WEB --> API
    CLI --> API
    INSP --> ENV_MCP
    INSP --> IK_MCP

    GRAPH -->|"Bearer JWT (langchain-mcp-adapters)"| ENV_MCP
    GRAPH -->|"Bearer JWT (langchain-mcp-adapters)"| IK_MCP
    GRAPH --> OLLAMA
    GRAPH --> GEMINI
    RAG -->|"OllamaEmbeddings"| OLLAMA
    GRAPH -.->|"CallbackHandler Traces (session_id)"| LF
```

### LangGraph İş Akışı

```mermaid
flowchart TD
    START(("Başlangıç")) --> ROUTER["supervisor_router (Mesaj Sınıflandırma)"]

    ROUTER -->|"envanter"| ENV["envanter_agent (Envanter MCP Araçları)"]
    ROUTER -->|"ik"| IK["ik_agent (İK MCP + politika_ara RAG)"]
    ROUTER -->|"genel"| GENEL["genel_agent (Genel Kurumsal Yanıt)"]

    GENEL --> FINISH(("Bitiş"))

    ENV -->|"Araç çağrısı yok"| FINISH
    ENV -->|"Okuma aracı"| TOOL["tool_calistir (MCP / RAG Yürütücü)"]
    ENV -->|"Yazma aracı (stok_hareketi_ekle)"| HITL["insan_onayi (Human-in-the-Loop interrupt)"]

    IK -->|"Araç çağrısı yok"| FINISH
    IK -->|"Okuma / politika_ara"| TOOL
    IK -->|"Yazma aracı (izin_talebi_olustur)"| HITL

    HITL -->|"Onaylandı"| TOOL
    HITL -->|"Reddedildi (İptal Mesajı)"| FINISH

    TOOL -->|"Başarılı (Envanter)"| ENV
    TOOL -->|"Başarılı (İK)"| IK
    TOOL -->|"Geçici Araç Hatası"| RETRY["hata_yeniden_dene (En fazla 2 yeniden deneme)"]

    RETRY -->|"Deneme <= 2"| TOOL
    RETRY -->|"Deneme > 2"| FALLBACK["hata_geri_donus (Kullanıcıya Anlaşılır Geri Dönüş)"]
    FALLBACK --> FINISH
```

---

## MCP ve RAG Araç Kataloğu

| Araç Adı | Sunucu / Modül | İşlem Tipi | Gerekli JWT Rolü | İnsan Onayı (HITL) | Açıklama |
| --- | --- | --- | --- | --- | --- |
| `stok_sorgula` | Envanter MCP (`:8001`) | Okuma | `standart` / `yetkili` | Hayır | Ürün kodu (`URN-xxxx`), ürün adı veya depo koduna göre stok sorgular |
| `kritik_stok_listele` | Envanter MCP (`:8001`) | Okuma | `standart` / `yetkili` | Hayır | Minimum stok altındaki veya tükenmiş ürünleri kritiklik sırasıyla listeler |
| `depo_ozeti` | Envanter MCP (`:8001`) | Okuma | `standart` / `yetkili` | Hayır | 5 depo (`IST-MERKEZ`, `ANK-LOJISTIK`, `IZM-EGE`, `BRS-URETIM`, `ADN-GUNEY`) için toplu istatistik döner |
| `stok_hareketi_ekle` | Envanter MCP (`:8001`) | **Yazma** | **`yetkili`** | **Evet** | Stok giriş/çıkış hareketi işler; eksi stok oluşumunu engeller |
| `izin_bakiyesi_sorgula` | İK MCP (`:8002`) | Okuma | `standart` / `yetkili` | Hayır | Sicil no (`EMP-xxxx`) veya ad-soyad ile yıllık/mazeret/hastalık izin bakiyelerini döner |
| `izin_talebi_olustur` | İK MCP (`:8002`) | **Yazma** | **`yetkili`** | **Evet** | Tarih çakışması ve bakiye doğrulaması yaparak yeni izin talebi oluşturur |
| `politika_ara` | FAISS RAG (`agents/rag.py`) | Okuma | `standart` / `yetkili` | Hayır | `docs/` altındaki 6 kurumsal İK politikası belgesinde anlamsal arama yapar |

---

## Teknoloji Yığını

- **MCP Sunucuları:** Python 3.11+, Resmi MCP SDK (`mcp<2`, **FastMCP** Streamable HTTP), Starlette, Uvicorn, Pydantic v2, PyJWT, SQLite
- **Ajan Orkestrasyonu & RAG:** LangGraph, LangChain, `langchain-mcp-adapters`, `langgraph-checkpoint-sqlite`, FAISS (`faiss-cpu`), Ollama Embeddings (`nomic-embed-text`)
- **LLM Sağlayıcıları:** Yerel **Ollama** (`llama3.2:latest` vb.) ve **Google Gemini API** (`gemini-2.5-flash`) — `config.yaml` üzerinden tek satırla değiştirilebilir
- **Web & API:** FastAPI, Vanilla HTML/CSS/JS (sıfır harici frontend bağımlılığı), HTTPX CLI istemcisi
- **Gözlemlenebilirlik & Test:** Langfuse v2 (Self-Hosted PostgreSQL 15 veya Langfuse Cloud), Pytest, Pytest-Asyncio, Ruff, Docker Compose, GitHub Actions

---

## Proje Yapısı

```text
.
├── .github/workflows/ci.yml     # Ruff + Pytest + Docker Compose Build CI/CD pipeline
├── agents/
│   ├── api.py                   # FastAPI `/`, `/static`, `/chat` ve `/health` servisi (Port 8000)
│   ├── cli.py                   # Etkileşimli CLI sohbet ve onay istemcisi (180s timeout)
│   ├── config.py                # config.yaml ve .env yükleyici
│   ├── graph.py                 # LangGraph Supervisor, Uzman Ajanlar, Retry, Fallback ve HITL
│   ├── llm.py                   # Ollama / Gemini sohbet modeli fabrikası (180s timeout)
│   ├── mcp_tools.py             # langchain-mcp-adapters Streamable HTTP MCP istemcisi
│   ├── observability.py         # Langfuse CallbackHandler (session_id gruplama, Cloud/Local)
│   ├── rag.py                   # FAISS + Ollama Embeddings tabanlı `politika_ara` RAG aracı
│   ├── state.py                 # Açık LangGraph AgentState şeması
│   ├── static/                  # Sıfır bağımlılıklı tek sayfalık HTML/CSS/JS web sohbet arayüzü
│   │   ├── index.html
│   │   ├── style.css
│   │   └── app.js
│   └── Dockerfile
├── docs/                        # 6 kurgusal İK politikası dokümanı (RAG kaynağı) + ekran görüntüleri
│   ├── 01_yillik_ve_mazeret_izin_politikasi.md
│   ├── 02_hastalik_ve_rapor_izni_politikasi.md
│   ├── 03_fazla_mesai_ve_calisma_saatleri.md
│   ├── 04_uzaktan_ve_hibrit_calisma_politikasi.md
│   ├── 05_yan_haklar_ve_destekler.md
│   ├── 06_harcirah_ve_seyahat_politikasi.md
│   └── screenshots/             # Canlı uygulama ekran görüntüleri
├── eval/
│   ├── dataset.json             # 40 soruluk dengeli değerlendirme + edge-case seti
│   ├── run_eval.py              # Ollama & Gemini karşılaştırma ve raporlama betiği
│   └── sonuclar.md              # Üretilen Markdown değerlendirme karşılaştırma tablosu
├── servers/
│   ├── common/                  # Paylaşılan JWT/Bearer doğrulama, CORS ve token_cli
│   ├── envanter/                # Envanter FastMCP sunucusu (Port 8001, 240 kurgusal ürün)
│   └── ik/                      # İK FastMCP sunucusu (Port 8002, 25 kurgusal çalışan)
├── tests/                       # Faz 1 + Faz 2 + Faz 3 kapsamlı pytest paketi (35 test)
├── config.yaml                  # LLM sağlayıcısı (ollama / gemini), RAG, MCP ve timeout
├── docker-compose.yml           # envanter + ik + agent-api + langfuse + langfuse-db
├── .env.example
├── pyproject.toml
└── README.md
```

---

## Hızlı Başlangıç ve Kurulum

### 1. Depoyu Klonlama ve Ortam Değişkenleri

```bash
git clone https://github.com/hndnacar/agentic_asistan.git
cd agentic_asistan

cp .env.example .env
# Windows PowerShell:
# Copy-Item .env.example .env
```

### 2. LLM ve Embedding Modellerini Hazırlama

- **Yerel Ollama ile çalışmak için (varsayılan):** Ana makinede Ollama servisinin açık olduğundan emin olun ve modelleri indirin:
  ```bash
  ollama pull llama3.2:latest
  ollama pull nomic-embed-text
  ```
- **Google Gemini API ile çalışmak için:** `config.yaml` içinde `llm.provider: gemini` seçin ve `.env` dosyasına `GEMINI_API_KEY=...` değerini ekleyin.
- **Langfuse Cloud vs. Yerel Docker:** `.env` içinde `LANGFUSE_CLOUD_PUBLIC_KEY` ve `LANGFUSE_CLOUD_SECRET_KEY` doluysa uygulama otomatik olarak **Langfuse Cloud**'a; boşsa `docker-compose.yml` içindeki yerel Langfuse servisine (`http://localhost:3000`) bağlanır.

### 3. Tüm Servisleri Docker Compose ile Başlatma

```bash
docker compose up -d --build
docker compose ps
```

| Servis | Adres | Açıklama |
| --- | --- | --- |
| **Web Sohbet Arayüzü & API** | `http://localhost:8000/` (`GET /health`) | Statik web sohbet UI, `/chat` ve HITL onay API'si |
| **Envanter MCP** | `http://localhost:8001/health` | 240 kurgusal ürün, 4 MCP aracı (`/mcp`) |
| **İK MCP** | `http://localhost:8002/health` | 25 kurgusal çalışan, 2 MCP aracı (`/mcp`) |
| **Langfuse UI** | `http://localhost:3000` | Trace & Session izleme (`admin@ornek-kurum.local` / `kurumsal123`) |

---

## Kullanım Rehberi

### Web Sohbet Arayüzü (`http://localhost:8000/`)

1. Tarayıcınızda **`http://localhost:8000/`** adresini açın.
2. Sol üstteki **Rol** menüsünden `standart` (salt okuma) veya `yetkili` (okuma + yazma) rolünü seçin.
3. Hızlı başlangıç butonlarından birine tıklayın veya kendi sorunuzu yazıp `Enter` ile gönderin.
4. Yazma araçlarında açılan **İnsan Onayı Gerekli** kartından işlemi **Onayla** veya **Reddet** butonlarıyla kontrol edin.
5. Yeni bir konuşma başlatmak için sağ üstteki **Yeni sohbet** butonuna tıklayarak yeni bir `session_id` oluşturun.

### CLI İstemcisi

```bash
python -m agents.cli --url http://localhost:8000 --rol yetkili
```

### REST API (`/chat`)

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-oturum-1",
    "message": "URN-0001 stok durumunu getir",
    "rol": "standart"
  }'
```

Örnek yanıt:

```json
{
  "session_id": "demo-oturum-1",
  "durum": "tamamlandi",
  "secilen_ajan": "envanter",
  "kullanilan_araclar": ["stok_sorgula"],
  "yanit": "URN-0001 kodlu KuzeyTek 27 inç IPS Ofis Monitörü Seri-A ürününün mevcut stoğu 5 adet, minimum stok eşiği 8 adettir (kritik seviyede).",
  "onay_istegi": null
}
```

### MCP Inspector ile Doğrudan MCP Testi

1. Test JWT token'larını üretin:
   ```bash
   python -m servers.common.token_cli --rol standart --sub izleyici@ornek-kurum.local
   python -m servers.common.token_cli --rol yetkili --sub yonetici@ornek-kurum.local
   ```
2. Inspector'ı başlatın:
   ```bash
   npx @modelcontextprotocol/inspector
   ```
3. **Transport Type:** `Streamable HTTP`, **URL:** `http://localhost:8001/mcp` veya `http://localhost:8002/mcp`, **Custom Header:** `Authorization: Bearer <TOKEN>`.
4. `standart` token ile okuma araçlarının çalıştığını ve yazma araçlarının yetki hatası verdiğini; `yetkili` token ile yazma işlemlerinin veritabanını güncellediğini doğrulayın.

---

## Testler, Kalite ve CI/CD

### Yerel Test ve Lint Çalıştırma

```bash
pip install -e ".[agents,dev]"
ruff check servers agents eval tests
pytest -v
```

### Test Kapsamı (`35/35 PASSED`)

| Test Modülü | Kapsam |
| --- | --- |
| `tests/test_auth.py` | Sağlık ucu, eksik/bozuk/süresi dolmuş/hatalı issuer JWT doğrulaması ve geçerli MCP oturumu |
| `tests/test_envanter_server.py` | 240+ deterministik seed, stok sorgulama, kritik stok, depo özeti, RBAC ve stok giriş/çıkış kuralları |
| `tests/test_ik_server.py` | İzin bakiyesi sorgulama, RBAC, tarih çakışması ve bakiye düşümü doğrulamaları |
| `tests/test_agent_graph.py` | Supervisor yönlendirme, retry (max 2) + fallback, HITL onay/red, checkpointer hafıza, FAISS RAG, LLM fabrikası |
| `tests/test_agent_api.py` | FastAPI `/`, `/static`, `/health`, `/chat`, kullanılan araç raporlaması ve HITL duraklatma/devam etme |
| `tests/test_phase3_observability_eval.py` | 180s timeout, Langfuse Cloud/Local seçimi, `session_id` gruplama, 40 soruluk benchmark ve rapor üretimi |

### GitHub Actions CI/CD (`.github/workflows/ci.yml`)

Her `push` ve `pull_request` işleminde otomatik olarak:
1. `ruff check servers agents eval tests` ile kod kalite ve stil kontrolü yapılır.
2. `pytest -v` ile tüm birim ve entegrasyon testleri çalıştırılır.
3. `docker compose config --quiet` ve `docker compose build envanter ik agent-api` ile konteyner imajları doğrulanır.

---

## Değerlendirme (40 Soruluk Benchmark)

`eval/dataset.json` 6 dengeli kategoriden (zor ve belirsiz edge-case senaryoları dahil) toplam **40 soru** içerir:
`envanter_okuma` (8) · `envanter_yazma` (6) · `ik_bakiye_talep` (6) · `ik_politika_rag` (8) · `genel` (6) · `zor_belirsiz_edge_case` (6).

### Ölçülen Metrikler
- **Doğru Agent Yönlendirme Oranı (%)**
- **Doğru Tool Seçimi Oranı (%)**
- **Cevap Doğruluğu (%)** *(anahtar bilgi kontrolü veya `--llm-judge` ile LLM-as-Judge)*
- **Ortalama Gecikme (sn)**
- **Toplam / Ortalama Token Kullanımı ve Tahmini Maliyet ($)**

### Çalıştırma Komutları

```bash
# Canlı Ollama (llama3.2:latest) + Gemini API (GEMINI_API_KEY tanımlıysa):
python -m eval.run_eval

# LLM-as-Judge ile cevap doğruluğu ölçümü:
python -m eval.run_eval --llm-judge

# Çevrimdışı / CI doğrulama amaçlı simülasyon çalıştırması:
python -m eval.run_eval --mode mock --output eval/sonuclar.md
```

Detaylı karşılaştırma tablosu ve kategori bazlı kırılım için: **[eval/sonuclar.md](eval/sonuclar.md)**

---

## Bilinen Sınırlamalar ve Geliştirme Yol Haritası

1. **Yerel Küçük Modellerde Araç Çağırma Tutarlılığı:** `llama3.2:latest` gibi 3B parametreli yerel Ollama modelleri, çok adımlı veya belirsiz Türkçe isteklerde zaman zaman yanlış araç parametresi seçebilir. Karmaşık üretim senaryolarında 7B/8B+ yerel modeller veya `config.yaml` üzerinden **Gemini** (`gemini-2.5-flash`) kullanılması önerilir.
2. **RAG Embedding Modeli Bağımlılığı:** `politika_ara` aracı canlı ortamda Ollama `nomic-embed-text` modelini gerektirir (çevrimdışı test/değerlendirme modunda yerel deterministik hash embedding fallback'i kullanılır).
3. **SQLite ve FAISS Ölçeklenebilirliği:** Tek dosyalı SQLite ve yerel FAISS indeksi geliştirme/orta ölçekli kurulumlar için idealdir; yüksek eşzamanlı üretim yüklerinde PostgreSQL + `pgvector` veya Qdrant önerilir.
4. **Hafif Self-Hosted Langfuse v2:** Yerel RAM/disk kullanımını düşük tutmak için tek konteynerli `langfuse/langfuse:2` + `postgres:15-alpine` tercih edilmiştir; yüksek hacimli kurulumlarda Langfuse Cloud veya ClickHouse tabanlı v3+ önerilir.
5. **JWT Kimlik Doğrulama Modeli:** Geliştirme kolaylığı için simetrik `HS256` kullanılmıştır; üretimde kurumsal IdP (Keycloak, Entra ID, Okta) ile `RS256`/JWKS ve kısa ömürlü yenileme akışı kurulmalıdır.
6. **Tek Turlu İnsan Onayı (HITL) Kapsamı:** Mevcut `/chat` onay mekanizması aynı `session_id` üzerinde tek kullanıcılı etkileşimli onay için tasarlanmıştır; çok aşamalı yönetici onay zinciri ve bekleyen onay TTL temizliği sonraki sürüm hedefleri arasındadır.
