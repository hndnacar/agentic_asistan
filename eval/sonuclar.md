# Kurumsal Agentic Asistan — Değerlendirme (Benchmark) Sonuçları

- **Tarih:** 2026-11-27 07:35:33 UTC
- **Veri Seti:** `eval/dataset.json` (40 soru)

## Sağlayıcı Karşılaştırma Tablosu

| Sağlayıcı | Model | Durum | Soru | Doğru Agent (%) | Doğru Tool (%) | Cevap Doğruluğu (%) | Ort. Gecikme (sn) | Toplam Token | Ort. Token | Tahmini Maliyet ($) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ollama` | `llama3.2:latest` | Simülasyon | 40 | 100.0% | 100.0% | 100.0% | 0.01 | 15120 | 378.0 | $0.00000 |
| `gemini` | `gemini-2.5-flash` | Simülasyon | 40 | 100.0% | 100.0% | 100.0% | 0.01 | 15120 | 378.0 | $0.00354 |

## Kategori Dağılımı — `ollama` (`llama3.2:latest`)

| Kategori | Soru | Doğru Agent (%) | Doğru Tool (%) | Cevap Doğruluğu (%) | Ort. Gecikme (sn) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `envanter_okuma` | 8 | 100.0% | 100.0% | 100.0% | 0.01 |
| `envanter_yazma` | 6 | 100.0% | 100.0% | 100.0% | 0.02 |
| `genel` | 6 | 100.0% | 100.0% | 100.0% | 0.00 |
| `ik_bakiye_talep` | 6 | 100.0% | 100.0% | 100.0% | 0.01 |
| `ik_politika_rag` | 8 | 100.0% | 100.0% | 100.0% | 0.01 |
| `zor_belirsiz_edge_case` | 6 | 100.0% | 100.0% | 100.0% | 0.01 |

## Kategori Dağılımı — `gemini` (`gemini-2.5-flash`)

| Kategori | Soru | Doğru Agent (%) | Doğru Tool (%) | Cevap Doğruluğu (%) | Ort. Gecikme (sn) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `envanter_okuma` | 8 | 100.0% | 100.0% | 100.0% | 0.01 |
| `envanter_yazma` | 6 | 100.0% | 100.0% | 100.0% | 0.02 |
| `genel` | 6 | 100.0% | 100.0% | 100.0% | 0.01 |
| `ik_bakiye_talep` | 6 | 100.0% | 100.0% | 100.0% | 0.01 |
| `ik_politika_rag` | 8 | 100.0% | 100.0% | 100.0% | 0.01 |
| `zor_belirsiz_edge_case` | 6 | 100.0% | 100.0% | 100.0% | 0.02 |
