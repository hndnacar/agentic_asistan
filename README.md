<div align="center">

# Kurumsal Agentic Asistan

**FastMCP Sunucuları · LangGraph Çoklu Ajan Mimarisi · FAISS & Ollama RAG · Human-in-the-Loop · JWT/RBAC · Langfuse Gözlemlenebilirlik**

[![CI](https://github.com/hndnacar/agentic_asistan/actions/workflows/ci.yml/badge.svg)](https://github.com/hndnacar/agentic_asistan/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastMCP](https://img.shields.io/badge/MCP-FastMCP%20Streamable%20HTTP-0F766E)](https://modelcontextprotocol.io/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)](https://www.langchain.com/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Langfuse](https://img.shields.io/badge/Observability-Langfuse-6366F1)](https://langfuse.com/)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)

*Kurumsal **Envanter/Depo** ve **İnsan Kaynakları (İK)** operasyonlarını JWT/RBAC yetkilendirmesi, çift katmanlı yazma koruması (Human-in-the-Loop + rol denetimi), anlamsal politika araması (FAISS RAG), kalıcı konuşma hafızası ve uçtan uca izlenebilirlikle yöneten üretime hazır çoklu ajan yapay zekâ platformu.*

</div>

---

## İçindekiler

- [Proje Özeti ve Mimari Yaklaşım](#proje-özeti-ve-mimari-yaklaşım)
- [Ekran Görüntüleri](#ekran-görüntüleri)
- [Uçtan Uca Mimari ve LangGraph İş Akışı](#uçtan-uca-mimari-ve-langgraph-iş-akışı)
- [Güvenlik, JWT/RBAC ve Human-in-the-Loop (HITL)](#güvenlik-jwtrbac-ve-human-in-the-loop-hitl)
- [MCP Araç Kataloğu ve FAISS RAG Bilgi Bankası](#mcp-araç-kataloğu-ve-faiss-rag-bilgi-bankası)
- [Yapılandırma ve Sağlayıcı Yönetimi](#yapılandırma-ve-sağlayıcı-yönetimi)
- [Teknoloji Yığını](#teknoloji-yığını)
- [Proje Yapısı](#proje-yapısı)
- [Hızlı Başlangıç ve Kurulum](#hızlı-başlangıç-ve-kurulum)
- [Kullanım Rehberi](#kullanım-rehberi)
- [Testler, Kalite ve CI/CD](#testler-kalite-ve-cicd)
- [Değerlendirme (40 Soruluk Benchmark)](#değerlendirme-40-soruluk-benchmark)
- [Bilinen Sınırlamalar ve Geliştirme Yol Haritası](#bilinen-sınırlamalar-ve-geliştirme-yol-haritası)

---

## Proje Özeti ve Mimari Yaklaşım

Kurumsal şirketlerde **envanter/depo verileri**, **çalışan izin kayıtları** ve **yazılı İK politika dokümanları** genellikle birbirinden kopuk sistemlerde tutulur. Büyük dil modellerine (LLM) bu kurumsal kaynaklara doğrudan ve kontrolsüz erişim verilmesi ise yetkisiz veri değişikliği, halüsinasyon ve denetlenemezlik risklerini doğurur.

**Kurumsal Agentic Asistan**, bu problemi çözmek amacıyla **Python 3.11+** üzerinde üç katmanlı (3 fazlı), modüler ve savunmada derinlik (*defense-in-depth*) prensibine dayanan uçtan uca bir agentic platform olarak tasarlanmıştır:

| Faz | Kapsam | Temel Bileşenler ve Kazanımlar |
| --- | --- | --- |
| **Faz 1 — MCP Sunucuları & Veri Katmanı** | Envanter ve İK servislerinin standart Model Context Protocol (MCP) ile sunulması | Resmi Python MCP SDK (**FastMCP** Streamable HTTP), SQLite veritabanları, deterministik kurgusal seed betikleri (**240 ürün / 5 depo** + **25 çalışan**), **JWT / Bearer** kimlik doğrulaması (`JWTTokenVerifier`), **`yetkili` rol (RBAC)** denetimi, eksi stok ve tarih çakışması iş kuralları |
| **Faz 2 — LangGraph Çoklu Ajan, RAG & API** | Çoklu ajan orkestrasyonu, güvenli yazma onayı ve istemci arayüzleri | **Supervisor / Router** + 3 uzman ajan (`envanter`, `ik`, `genel`), `langchain-mcp-adapters`, **FAISS + Ollama Embeddings (`nomic-embed-text`)** ile `politika_ara` RAG deposu, geçici araç hatalarında **en fazla 2 yeniden deneme + geri dönüş düğümü**, yazma araçları öncesi **Human-in-the-Loop (`interrupt`)**, `AsyncSqliteSaver` kalıcı konuşma hafızası, `config.yaml` ile **Ollama / Gemini** geçişi, **FastAPI**, sıfır bağımlılıklı **Web Sohbet UI** ve **CLI** |
| **Faz 3 — Gözlemlenebilirlik, Eval & CI/CD** | İzlenebilirlik, nicel kalite ölçümü ve sürekli entegrasyon | `session_id` bazlı **Langfuse** `CallbackHandler` trace gruplama (otomatik Cloud / yerel Docker seçimi), zor/belirsiz edge-case'leri içeren **40 soruluk benchmark** (`eval/dataset.json` + `eval/run_eval.py` -> `eval/sonuclar.md`), **35 pytest testi** ve **GitHub Actions** CI/CD (`ruff` + `pytest` + Docker Compose build) |

> **Veri Gizliliği Notu:** Depodaki tüm ürün, çalışan ve kurumsal İK politikası kayıtları **%100 kurgusal/sentetiktir** (*Anadolu Kuzey Teknoloji A.Ş.*); hiçbir gerçek kurum veya kişisel veri içermez.

---

## Ekran Görüntüleri

Aşağıdaki **9 ekran görüntüsü** doğrudan çalışan canlı sistemden (`Ollama llama3.2:latest` + `nomic-embed-text` + `Envanter/İK FastMCP` + `FastAPI` + yerel `Langfuse`) yakalanmıştır.

### 1. Web Sohbet Arayüzü — Karşılama Ekranı ve Rol Seçimi
Sol üstte MCP sunucularına gönderilecek **JWT rol seçici** (`standart` salt okuma / `yetkili` okuma + yazma), canlı servis ve aktif LLM/Langfuse göstergesi, otomatik `session_id` rozeti ve tek tıkla denenebilen hızlı başlangıç istemleri yer alır.

![Web Sohbet Arayüzü Karşılama Ekranı](docs/screenshots/01_web_ui_ana_ekran.png)

### 2. Envanter Ajanı — Ürün Stok Sorgulama (`stok_sorgula`)
Supervisor yönlendiricisi mesajı **Envanter Ajanı**na iletir; ajan JWT ile Envanter MCP sunucusundaki `stok_sorgula` aracını çağırır ve yanıtın altında aktif ajan ile kullanılan araç rozetlerini (`Agent: envanter`, `Tool: stok_sorgula`) şeffaf biçimde sunar.

![Envanter Sorgulama ve MCP Araç Çağrısı](docs/screenshots/02_envanter_sorgu.png)

### 3. Envanter Ajanı — Depo Özeti ve Kritik Stok Analizi (`depo_ozeti`)
Belirli bir depo (`IST-MERKEZ`) veya tüm depolar için toplam stok miktarı, kritik stok eşiği altındaki ürün adedi ve tükenen ürün istatistikleri `depo_ozeti` MCP aracıyla anlık olarak toplanır.

![Depo Özeti ve Kritik Stok Analizi](docs/screenshots/05_depo_ozeti.png)

### 4. İK Ajanı — Çalışan İzin Bakiyesi Sorgulama (`izin_bakiyesi_sorgula`)
Supervisor, çalışan bazlı izin sorularını **İK Uzman Ajanı**na yönlendirir; ajan İK MCP sunucusundaki `izin_bakiyesi_sorgula` aracını çağırarak veritabanındaki güncel yıllık, mazeret ve hastalık izin bakiyelerini getirir (`Agent: ik`, `Tool: izin_bakiyesi_sorgula`).

![İK Çalışan İzin Bakiyesi Sorgulama](docs/screenshots/06_ik_izin_bakiyesi.png)

### 5. FAISS + Ollama Embeddings RAG — Kurumsal İK Politikası Araması (`politika_ara`)
Şirket içi kural ve prosedür sorularında İK Ajanı, `docs/` altındaki 6 Markdown politika dokümanından oluşturulan FAISS vektör indeksini `politika_ara` aracıyla sorgulayarak halüsinasyonsuz ve politikaya dayalı yanıt üretir (`Agent: ik`, `Tool: politika_ara`).

![FAISS RAG Kurumsal İK Politikası Araması](docs/screenshots/07_ik_politika_rag.png)

### 6. Human-in-the-Loop (İnsan Onayı) — Güvenli Yazma Akışı
`stok_hareketi_ekle` veya `izin_talebi_olustur` gibi veritabanını değiştiren bir araç çağrıldığında LangGraph grafiği `interrupt()` düğümünde duraklatılır; çağrılacak araç adı ve JSON argümanları kullanıcıya sunularak **Onayla / Reddet** kararı beklenir.

![Human-in-the-Loop Yazma Onayı](docs/screenshots/03_hitl_yazma_onayi.png)

### 7. Savunmada Derinlik (HITL + JWT/RBAC) — Yetkisiz Yazma Koruması
Kullanıcı `standart (Salt Okuma)` rolündeyken bir yazma işlemini onaylasa bile ikinci güvenlik katmanı devreye girer: MCP sunucusu JWT içindeki `rol` alanını `require_yetkili_role` ile denetler, veritabanına yazmayı reddeder ve ajanın kullanıcıya anlaşılır yetki uyarısı dönmesini sağlar.

![JWT RBAC Yetkisiz Yazma Koruması](docs/screenshots/08_rbac_yetki_korumasi.png)

### 8. Langfuse Gözlemlenebilirlik — `session_id` Bazlı Oturum İzleme
Her sohbet oturumu kendi `session_id` kimliği altında gruplanır; yönlendirme kararları, uzman ajan çağrıları, MCP/RAG araç süreleri, hata span'ları ve girdi/çıktı token kullanımı Langfuse arayüzünden uçtan uca izlenir.

![Langfuse Oturum İzleme Ekranı](docs/screenshots/04_langfuse_sessions.png)

### 9. FastAPI OpenAPI / Swagger Dokümantasyonu (`/docs`)
Agent API servisi (`/health` ve `/chat` uç noktaları, `Authorization` başlığı, Pydantic v2 `ChatRequest` / `ChatResponse` şemaları) standart OpenAPI 3.1 arayüzü üzerinden etkileşimli olarak incelenip test edilebilir.

![FastAPI OpenAPI Swagger Dokümantasyonu](docs/screenshots/09_fastapi_openapi_docs.png)

---

## Uçtan Uca Mimari ve LangGraph İş Akışı

### Sistem Mimarisi

```mermaid
flowchart LR
    subgraph Istemciler["İstemci Katmanı"]
        WEB["Web Sohbet Arayüzü (http://localhost:8000/)"]
        CLI["CLI İstemcisi (agents/cli.py, 180s timeout)"]
        DOCS["OpenAPI / Swagger (/docs)"]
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
        GEMINI["Google Gemini API (GEMINI_API_KEY)"]
    end

    subgraph MCPKatmani["MCP Sunucuları (FastMCP + JWT/RBAC)"]
        ENV_MCP["Envanter MCP (:8001/mcp)"]
        ENV_DB[("SQLite envanter.db (240 ürün / 5 depo)")]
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
    DOCS --> API
    INSP --> ENV_MCP
    INSP --> IK_MCP

    GRAPH -->|"Bearer JWT (langchain-mcp-adapters)"| ENV_MCP
    GRAPH -->|"Bearer JWT (langchain-mcp-adapters)"| IK_MCP
    GRAPH --> OLLAMA
    GRAPH --> GEMINI
    RAG -->|"OllamaEmbeddings (nomic-embed-text)"| OLLAMA
    GRAPH -.->|"CallbackHandler Traces (session_id)"| LF
```

### LangGraph İş Akışı (8 Düğüm & Koşullu Kenarlar)

```mermaid
flowchart TD
    START(("Başlangıç")) --> ROUTER["supervisor_router (JSON Sınıflandırma + Anahtar Kelime Yedeği)"]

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
    HITL -->|"Reddedildi (İptal ToolMessage + AIMessage)"| FINISH

    TOOL -->|"Başarılı / İş Kuralı Hatası (Envanter)"| ENV
    TOOL -->|"Başarılı / İş Kuralı Hatası (İK)"| IK
    TOOL -->|"Geçici Araç / Ağ Hatası"| RETRY["hata_yeniden_dene (En fazla 2 yeniden deneme)"]

    RETRY -->|"Deneme <= 2"| TOOL
    RETRY -->|"Deneme > 2"| FALLBACK["hata_geri_donus (Anlaşılır Geri Dönüş Mesajı)"]
    FALLBACK --> FINISH
```

### Açık `AgentState` Şeması ve Dayanıklılık Tasarımı

`agents/state.py` ve `agents/graph.py` içinde tanımlanan durum makinesi, üretim ortamında kararlı çalışmak için şu mühendislik önlemlerini uygular:

- **Açık Durum Şeması (`AgentState`):** `messages` (`add_messages` birleştirici), `secilen_ajan`, `yonlendirme_gerekcesi`, `kullanici_rolu`, `onay_gerekli`, `onay_durumu`, `bekleyen_onay_istegi`, `yeniden_deneme_sayisi`, `son_tool_basarisiz` ve `son_hata` alanlarını taşır.
- **Dayanıklı Yönlendirme:** `supervisor_router` öncelikle LLM'den `{"ajan": "...", "gerekce": "..."}` JSON çıktısı alır; ayrıştırma başarısız olursa deterministik anahtar kelime yedek sınıflandırıcısına (`_anahtar_kelime_ile_yedek_sinifla`) düşer.
- **Akıllı Hata Ayrımı (İş Kuralı vs. Geçici Hata):** `tool_calistir` düğümü; `yetkisiz işlem`, `geçersiz`, `yetersiz`, `bulunamadı`, `tarih çakışması` gibi deterministik iş kuralı hatalarını gereksiz yere yeniden denemez, doğrudan `ToolMessage(status="error")` olarak ajana iletir. Yalnızca geçici servis/ağ hatalarında `hata_yeniden_dene` (maks. 2 deneme) ve ardından `hata_geri_donus` düğümünü tetikler.
- **Argüman Temizleme:** Küçük açık kaynaklı modellerin isteğe bağlı parametrelere `null` veya boş string göndermesi durumunda `tool_calistir` bu alanları otomatik temizleyerek Pydantic şema hatalarını önler.
- **Konuşma Bütünlüğü:** HITL reddi veya fallback durumunda her bekleyen `tool_call_id` için eşleşen bir `ToolMessage` eklenir; böylece çok turlu oturum hafızası (`AsyncSqliteSaver`) bozulmadan devam eder.

---

## Güvenlik, JWT/RBAC ve Human-in-the-Loop (HITL)

Sistem, kurumsal verileri korumak için **iki bağımsız güvenlik katmanı** uygular:

1. **1. Katman — Ajan Orkestrasyonunda İnsan Onayı (HITL):**
   - `YAZMA_ARACLARI = {"stok_hareketi_ekle", "izin_talebi_olustur"}` kümesindeki herhangi bir araç çağrıldığında grafik `insan_onayi` düğümünde `langgraph.types.interrupt()` ile duraklatılır.
   - `/chat` API'si `durum: "onay_bekliyor"` ve `onay_istegi` (araç adı + JSON argümanları) döner.
   - Kullanıcı Web UI'daki **Onayla / Reddet** butonlarıyla, CLI'daki `[E/h]` istemiyle veya API'ye `onay: true/false` göndererek işlemi `Command(resume={"onay": ...})` üzerinden sürdürür veya iptal eder.
2. **2. Katman — MCP Sunucu Sınırında JWT Kimlik Doğrulama ve RBAC:**
   - Her iki FastMCP sunucusu (`:8001` ve `:8002`) gelen her HTTP isteğinde `Authorization: Bearer <JWT>` başlığını `JWTTokenVerifier` ile doğrular (imza, `exp`, `iss`, `sub`, `rol` zorunludur; geçersiz token HTTP `401 Unauthorized` döner).
   - Okuma araçları tüm geçerli roller (`standart` / `yetkili`) tarafından çağrılabilir.
   - Yazma araçları (`stok_hareketi_ekle`, `izin_talebi_olustur`) sunucu içinde `require_yetkili_role()` ile yalnızca `rol == "yetkili"` yetkisine izin verir.
   - Ek iş kuralları: Envanterde **eksi stok engellenir** (`cikis` miktarı mevcut stoğu aşamaz); İK'da **yetersiz bakiye** ve aktif izinlerle **tarih çakışması** engellenir.

---

## MCP Araç Kataloğu ve FAISS RAG Bilgi Bankası

### MCP ve RAG Araçları (Toplam 7 Araç)

| Araç Adı | Sunucu / Modül | İşlem Tipi | Gerekli JWT Rolü | İnsan Onayı (HITL) | Parametreler ve İş Kuralları |
| --- | --- | --- | --- | --- | --- |
| `stok_sorgula` | Envanter MCP (`:8001`) | Okuma | `standart` / `yetkili` | Hayır | `urun_kodu` (`URN-xxxx`), `urun_adi`, `depo`, `limit` (1–100). En az bir filtre zorunlu. |
| `kritik_stok_listele` | Envanter MCP (`:8001`) | Okuma | `standart` / `yetkili` | Hayır | `depo`, `sadece_tukenenler`, `limit` (1–200). Eksik miktara göre en kritik olandan sıralar. |
| `depo_ozeti` | Envanter MCP (`:8001`) | Okuma | `standart` / `yetkili` | Hayır | `depo` (opsiyonel). 5 depo (`IST-MERKEZ`, `ANK-LOJISTIK`, `IZM-EGE`, `BRS-URETIM`, `ADN-GUNEY`) için toplu istatistik. |
| `stok_hareketi_ekle` | Envanter MCP (`:8001`) | **Yazma** | **`yetkili`** | **Evet** | `urun_kodu`, `hareket_tipi` (`giris`/`cikis`), `miktar`, `aciklama`. Eksi stok oluşumunu engeller. |
| `izin_bakiyesi_sorgula` | İK MCP (`:8002`) | Okuma | `standart` / `yetkili` | Hayır | `calisan_id` (`EMP-xxxx`) veya `ad_soyad`. Yıllık, mazeret, hastalık bakiyeleri ve son talepleri döner. |
| `izin_talebi_olustur` | İK MCP (`:8002`) | **Yazma** | **`yetkili`** | **Evet** | `calisan_id`, `izin_turu` (`yillik`/`mazeret`/`hastalik`), ISO tarih aralığı, `aciklama`. Çakışma ve bakiye kontrolü yapar. |
| `politika_ara` | FAISS RAG (`agents/rag.py`) | Okuma | `standart` / `yetkili` | Hayır | `sorgu` (2–300 karakter). 6 kurumsal İK politikası dokümanında anlamsal benzerlik araması (`top_k=4`). |

### Kurumsal İK Politika Dokümanları (FAISS RAG Kaynakları)

`PolitikaRAGDeposu`, `docs/` klasöründeki belgeleri paragraf sınırlarına saygılı biçimde parçalar (`chunk_size=600`, `chunk_overlap=100`), `nomic-embed-text` ile vektörleştirir ve `data/faiss_index/.index_hash` (SHA-256) imzasıyla doküman veya model değiştiğinde indeksi otomatik yeniler:

| Dosya | Konu Kapsamı |
| --- | --- |
| `docs/01_yillik_ve_mazeret_izin_politikasi.md` | Kıdeme göre yıllık ücretli izin hakları, devir kuralları ve evlilik/doğum/vefat mazeret izinleri |
| `docs/02_hastalik_ve_rapor_izni_politikasi.md` | Sağlık raporu bildirim süreleri, tek hekim/heyet raporları ve İK onay süreçleri |
| `docs/03_fazla_mesai_ve_calisma_saatleri.md` | Haftalık çalışma saatleri, hafta içi (%50 / 1,5x) ve hafta sonu/tatil (%100 / 2x) mesai katsayıları ve serbest zaman hakları |
| `docs/04_uzaktan_ve_hibrit_calisma_politikasi.md` | Ofis/ev hibrit gün dağılımı, ekipman desteği ve bilgi güvenliği kuralları |
| `docs/05_yan_haklar_ve_destekler.md` | Yemek kartı, servis/ulaşım, özel sağlık sigortası ve yıllık eğitim bütçesi |
| `docs/06_harcirah_ve_seyahat_politikasi.md` | Yurt içi/dışı seyahat onayı, günlük harcırah limitleri ve masraf beyanı kuralları |

---

## Yapılandırma ve Sağlayıcı Yönetimi

Sistem tüm kritik ayarları `config.yaml` dosyasından okur ve `.env` / ortam değişkenleriyle ezilmesine izin verir:

- **LLM Sağlayıcı Geçişi:** `config.yaml` içinde `llm.provider: ollama` (`llama3.2:latest`) veya `llm.provider: gemini` (`gemini-2.5-flash`) seçilebilir; `LLM_PROVIDER`, `OLLAMA_MODEL`, `GEMINI_MODEL`, `LLM_TIMEOUT_SECONDS` (varsayılan `180s`) ortam değişkenleriyle anlık değiştirilebilir.
- **Otomatik Langfuse Mod Seçimi (`agents/observability.py`):**
  1. `LANGFUSE_ENABLED=false` ise izleme devre dışıdır (`disabled`).
  2. `LANGFUSE_CLOUD_PUBLIC_KEY` + `LANGFUSE_CLOUD_SECRET_KEY` doluysa otomatik **Langfuse Cloud**'a (`cloud`) bağlanır.
  3. `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` doluysa `LANGFUSE_HOST` adresine göre `cloud` veya `local` seçer.
  4. Aksi halde `docker-compose.yml` içindeki yerel Langfuse servisine (`http://langfuse:3000`, `local`) bağlanır.
  5. Hem Langfuse Python SDK v2 (`langfuse/langfuse:2` konteyneri) hem de v3+ (`langfuse.langchain.CallbackHandler`) ile uyumludur.

---

## Teknoloji Yığını

- **MCP Sunucuları:** Python 3.11+, Resmi MCP SDK (`mcp>=1.26,<2`, **FastMCP** Streamable HTTP), Starlette, Uvicorn, Pydantic v2, PyJWT, SQLite
- **Ajan Orkestrasyonu & RAG:** LangGraph, LangChain 1.x, `langchain-mcp-adapters`, `langgraph-checkpoint-sqlite` (`aiosqlite`), FAISS (`faiss-cpu`), Ollama Embeddings (`nomic-embed-text`), PyYAML
- **LLM Sağlayıcıları:** Yerel **Ollama** (`llama3.2:latest`, `mistral:latest` vb.) ve **Google Gemini API** (`gemini-2.5-flash`)
- **Web & API:** FastAPI (OpenAPI 3.1), Vanilla HTML/CSS/JS (sıfır harici frontend bağımlılığı), HTTPX CLI istemcisi
- **Gözlemlenebilirlik, Test & DevOps:** Langfuse v2 (Self-Hosted PostgreSQL 15-alpine veya Langfuse Cloud), Pytest, Pytest-Asyncio, Ruff, Docker Compose, GitHub Actions

---

## Proje Yapısı

```text
.
├── .github/workflows/ci.yml     # Ruff + Pytest + Docker Compose Build CI/CD pipeline
├── agents/
│   ├── api.py                   # FastAPI `/`, `/static`, `/chat`, `/health`, `/docs` servisi (Port 8000)
│   ├── cli.py                   # Etkileşimli CLI sohbet ve HITL onay istemcisi (180s timeout)
│   ├── config.py                # config.yaml ve .env yükleyici
│   ├── graph.py                 # LangGraph Supervisor, 3 Uzman Ajan, Retry, Fallback ve HITL
│   ├── llm.py                   # Ollama / Gemini sohbet modeli fabrikası (180s timeout)
│   ├── mcp_tools.py             # langchain-mcp-adapters Streamable HTTP MCP istemcisi
│   ├── observability.py         # Langfuse CallbackHandler (session_id gruplama, Cloud/Local)
│   ├── rag.py                   # FAISS + Ollama Embeddings tabanlı `politika_ara` RAG aracı
│   ├── state.py                 # Açık LangGraph AgentState şeması ve YAZMA_ARACLARI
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
│   └── screenshots/             # 9 canlı uygulama ekran görüntüsü (2560x1640 Retina PNG)
├── eval/
│   ├── dataset.json             # 40 soruluk 6 kategorili dengeli değerlendirme + edge-case seti
│   ├── run_eval.py              # Ollama & Gemini karşılaştırma, LLM-as-Judge ve raporlama betiği
│   └── sonuclar.md              # Üretilen Markdown değerlendirme karşılaştırma tablosu
├── servers/
│   ├── common/                  # Paylaşılan JWT/Bearer doğrulama, CORS ve token_cli
│   ├── envanter/                # Envanter FastMCP sunucusu (Port 8001, 240 kurgusal ürün, 5 depo)
│   └── ik/                      # İK FastMCP sunucusu (Port 8002, 25 kurgusal çalışan)
├── tests/                       # Faz 1 + Faz 2 + Faz 3 kapsamlı pytest paketi (35 test)
├── config.yaml                  # LLM sağlayıcısı (ollama / gemini), RAG, MCP ve timeout
├── docker-compose.yml           # envanter + ik + agent-api + langfuse + langfuse-db (5 servis)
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

### 3. Tüm Servisleri Docker Compose ile Başlatma (Önerilen)

```bash
docker compose up -d --build
docker compose ps
```

| Servis | Adres | Açıklama |
| --- | --- | --- |
| **Web Sohbet Arayüzü & API** | `http://localhost:8000/` (`GET /health`, `GET /docs`) | Statik web sohbet UI, `/chat` ve HITL onay API'si |
| **Envanter MCP** | `http://localhost:8001/health` (`/mcp`) | 240 kurgusal ürün, 5 depo, 4 MCP aracı |
| **İK MCP** | `http://localhost:8002/health` (`/mcp`) | 25 kurgusal çalışan, 2 MCP aracı |
| **Langfuse UI** | `http://localhost:3000` | Trace & Session izleme (`admin@ornek-kurum.local` / `kurumsal123`) |

### 4. Docker Olmadan Yerel Python ile Çalıştırma

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[agents,dev]"

# 3 ayrı terminalde servisleri başlatın:
python -m servers.envanter.server
python -m servers.ik.server

# Agent API için yerel adresleri belirtin:
# Linux/macOS: export OLLAMA_BASE_URL=http://127.0.0.1:11434 ENVANTER_MCP_URL=http://127.0.0.1:8001/mcp IK_MCP_URL=http://127.0.0.1:8002/mcp
python -m agents.api
```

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
# Oturum içi komutlar: /yeni (yeni session_id), /cikis (çıkış)
```

### REST API (`/chat` — Normal Sorgu ve HITL Onay Akışı)

```bash
# 1) Normal okuma sorgusu
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-oturum-1",
    "message": "URN-0001 stok durumunu getir",
    "rol": "standart"
  }'
```

Örnek okuma yanıtı:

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

```bash
# 2) Yazma isteği (durum: "onay_bekliyor" döner) ve aynı session_id ile onaylama
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-oturum-2",
    "message": "URN-0001 için 5 adet mal kabul stok girişi ekle.",
    "rol": "yetkili"
  }'

curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-oturum-2",
    "onay": true,
    "rol": "yetkili"
  }'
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
2. `pytest -v` (`LANGFUSE_ENABLED=false`) ile tüm 35 birim ve entegrasyon testi çalıştırılır.
3. `docker compose config --quiet` ve `docker compose build envanter ik agent-api` ile konteyner imajları doğrulanır.

---

## Değerlendirme (40 Soruluk Benchmark)

`eval/dataset.json` 6 dengeli kategoriden (zor ve belirsiz edge-case senaryoları dahil) toplam **40 soru** içerir:

| Kategori | Soru Sayısı | Kapsam |
| --- | ---: | --- |
| `envanter_okuma` | 8 | Ürün kodu/adı/depo sorgulama, kritik stoklar ve depo özetleri |
| `envanter_yazma` | 6 | Stok giriş/çıkış hareketleri, HITL onay tetikleme ve iş kuralları |
| `ik_bakiye_talep` | 6 | Çalışan izin bakiyeleri ve yeni izin talebi oluşturma akışları |
| `ik_politika_rag` | 8 | 6 İK politikası dokümanından anlamsal bilgi çıkarma (`politika_ara`) |
| `genel` | 6 | Selamlama, yetenek soruları ve araçsız genel kurumsal sohbet |
| `zor_belirsiz_edge_case` | 6 | Belirsiz ifadeler, hatalı kodlar, eksi stok / tarih çakışması / yetkisiz rol senaryoları |

### Ölçülen Metrikler
- **Doğru Agent Yönlendirme Oranı (%)**
- **Doğru Tool Seçimi Oranı (%)**
- **Cevap Doğruluğu (%)** *(anahtar bilgi kontrolü veya `--llm-judge` ile LLM-as-Judge)*
- **Ortalama Gecikme (sn)**
- **Toplam / Ortalama Token Kullanımı ve Tahmini Maliyet ($)** *(yerel Ollama = `$0.00`, Gemini 2.5 Flash = `$0.15 / $0.60 per 1M token`)*

### Benchmark Çalıştırma Komutları

```bash
# Canlı Ollama (llama3.2:latest) + Gemini API (GEMINI_API_KEY tanımlıysa):
python -m eval.run_eval

# LLM-as-Judge ile cevap doğruluğu ölçümü:
python -m eval.run_eval --llm-judge

# Çevrimdışı / CI doğrulama amaçlı deterministik simülasyon çalıştırması:
python -m eval.run_eval --mode mock --output eval/sonuclar.md
```

Üretilen son karşılaştırma raporu (CI doğrulama/simülasyon hattı: 40/40 soru, `%100` agent/tool/cevap tutarlılığı, tahmini Gemini maliyeti `$0.00354` vs. yerel Ollama `$0.00000`) ve kategori bazlı kırılım için: **[eval/sonuclar.md](eval/sonuclar.md)**

---

## Bilinen Sınırlamalar ve Geliştirme Yol Haritası

1. **Yerel Küçük Modellerde Araç Çağırma Tutarlılığı:** `llama3.2:latest` gibi 3B parametreli yerel Ollama modelleri, çok adımlı veya belirsiz Türkçe isteklerde zaman zaman yanlış araç parametresi seçebilir. Karmaşık üretim senaryolarında 7B/8B+ yerel modeller veya `config.yaml` üzerinden **Gemini** (`gemini-2.5-flash`) kullanılması önerilir.
2. **RAG Embedding Modeli Bağımlılığı:** `politika_ara` aracı canlı ortamda Ollama `nomic-embed-text` modelini gerektirir (çevrimdışı test/değerlendirme modunda yerel deterministik hash embedding fallback'i kullanılır).
3. **SQLite ve FAISS Ölçeklenebilirliği:** Tek dosyalı SQLite ve yerel FAISS indeksi geliştirme/orta ölçekli kurulumlar için idealdir; yüksek eşzamanlı üretim yüklerinde PostgreSQL + `pgvector` veya Qdrant önerilir.
4. **Hafif Self-Hosted Langfuse v2:** Yerel RAM/disk kullanımını düşük tutmak için tek konteynerli `langfuse/langfuse:2` + `postgres:15-alpine` tercih edilmiştir; yüksek hacimli kurulumlarda Langfuse Cloud veya ClickHouse tabanlı v3+ önerilir.
5. **JWT Kimlik Doğrulama Modeli:** Geliştirme kolaylığı için simetrik `HS256` kullanılmıştır; üretimde kurumsal IdP (Keycloak, Entra ID, Okta) ile `RS256`/JWKS ve kısa ömürlü yenileme akışı kurulmalıdır.
6. **Tek Turlu İnsan Onayı (HITL) Kapsamı:** Mevcut `/chat` onay mekanizması aynı `session_id` üzerinde tek kullanıcılı etkileşimli onay için tasarlanmıştır; çok aşamalı yönetici onay zinciri ve bekleyen onay TTL temizliği sonraki sürüm hedefleri arasındadır.
