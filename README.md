<div align="center">

# Asisten HR: Hybrid RAG dengan Kontrol Akses Berbasis Peran

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)
![Search](https://img.shields.io/badge/Search-BM25%20%2B%20Vektor%20(RRF)-2E8B57)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Gemini%20%7C%20Claude%20%7C%20OpenAI-6E56CF)

</div>

Chatbot HR internal yang menjawab pertanyaan karyawan **hanya berdasarkan dokumen resmi perusahaan**, menyertakan sumber di setiap jawaban, dan **tidak pernah membocorkan dokumen rahasia** kepada pengguna yang tidak berhak.

![Demo Asisten HR](docs/demo.jpg)

*Karyawan bertanya iuran JHT dan mendapat jawaban beserta sumbernya. Singkatan seperti "JHT" ditemukan berkat hybrid search. Pertanyaan gaji manager ditolak untuk peran Karyawan, lalu dijawab setelah masuk sebagai Tim HR, karena dokumen gaji disaring di database menurut peran.*

---

## Latar Belakang

| Masalah | Solusi di proyek ini |
|---|---|
| Tim HR menjawab pertanyaan yang sama berulang kali | Karyawan bertanya langsung ke asisten, 24 jam |
| LLM umum tidak tahu aturan internal dan bisa mengarang jawaban | *Retrieval-Augmented Generation*: LLM hanya menjawab dari pasal dokumen yang ditemukan |
| Dokumen sensitif (struktur gaji) tidak boleh terbaca semua karyawan | Filter hak akses dijalankan **di database** sebelum dokumen dikirim ke LLM |
| Data perusahaan tidak boleh keluar | Embedding lokal, dan LLM bisa dijalankan lokal lewat Ollama |

> Data memakai perusahaan fiktif *PT Nusantara Digital Solusi*: 6 dokumen kebijakan HR, dipecah menjadi 25 potongan per pasal.

## Fitur Utama

- **Jawaban bersumber.** Setiap fakta diberi nomor rujukan `[1]`, dan teks pasal aslinya bisa dibuka langsung di antarmuka.
- **Hybrid search.** Pencarian makna (vektor) digabung pencarian kata kunci (BM25, ditulis sendiri di `app/bm25.py`) dengan *Reciprocal Rank Fusion*, sehingga singkatan seperti JHT, JKK, atau PKWT tetap ditemukan.
- **Kontrol akses berbasis peran (RBAC).** Dokumen berlabel `akses: hr` disaring pada query vector database dan indeks BM25, sehingga tidak pernah masuk ke prompt untuk peran `karyawan`.
- **Guardrail dua lapis.**
  1. Jika tidak ada potongan yang maknanya cukup dekat atau memuat kata kunci pertanyaan, asisten langsung menolak tanpa memanggil LLM.
  2. Jika LLM menilai dokumen tidak memuat jawaban, ia membalas dengan kalimat penolakan baku.
- **Multi-provider LLM.** Ollama (lokal), Gemini, Claude, dan OpenAI melalui satu antarmuka (`app/llm.py`). Penyedia dipilih lewat `.env` atau menu model di kotak input.
- **Tambah dokumen dari antarmuka.** Tim HR bisa mengunggah `.md` atau `.pdf` (maks. 5 MB). Dokumen langsung dipotong, di-embed, dan bisa ditanyakan tanpa membangun ulang seluruh database. Peran karyawan ditolak di sisi server.
- **Tahan gangguan.** Penyedia tanpa API key otomatis jatuh ke mode tanpa AI. Batas kuota Gemini (HTTP 429) ditangani dengan *retry* otomatis.
- **Evaluasi otomatis.** 34 pertanyaan uji mengukur retrieval (vektor vs hybrid), kebocoran akses, ketepatan jawaban (termasuk penilaian LLM-as-a-judge), dan ketepatan penolakan.

## Arsitektur

```mermaid
flowchart LR
    subgraph Ingest["1 · Ingest (sekali)"]
        D[Dokumen .md / .pdf] --> C[Chunking per pasal<br/>+ metadata akses]
        C --> E1[Embedding multibahasa<br/>lokal, ONNX]
        E1 --> V[(ChromaDB)]
    end

    subgraph Query["2 · Tanya jawab"]
        Q[Pertanyaan + peran] --> E2[Embedding]
        Q --> B[BM25<br/>kata kunci]
        E2 --> R{Gabung RRF<br/>+ filter akses}
        B --> R
        V --> R
        R -->|tidak ada yang relevan| T[Tolak tanpa LLM]
        R -->|potongan relevan| L[LLM<br/>Ollama · Gemini · Claude · OpenAI]
        L --> A[Jawaban + sumber]
    end
```

## Hasil Evaluasi

Dijalankan dengan `python -m eval.jalankan_eval --semua` pada 34 pertanyaan uji:
- 20 pertanyaan umum yang jawabannya ada di dokumen;
- 9 pertanyaan **istilah persis** (singkatan seperti JHT, JKK, SPL, PKWT, SP1) yang jawabannya ada di dokumen;
- 5 pertanyaan yang harus ditolak (2 di antaranya pertanyaan gaji dari peran karyawan).

**Retrieval dan keamanan** (tidak bergantung pada LLM)

| Mode pencarian | Umum | Istilah persis | Total hit@4 | Potongan rahasia bocor ke karyawan |
|---|---|---|---|---|
| Vektor saja | 20/20 | 2/9 | 22/29 (76%) | 0 |
| **Hybrid (vektor + BM25)** | **20/20** | **6/9** | **26/29 (90%)** | **0** |

Contoh: untuk "Berapa iuran JHT bagian saya?", pencarian vektor tidak menemukan pasal BPJS Ketenagakerjaan sama sekali (jarak cosine 0,81, di atas ambang), sedangkan BM25 menaruhnya di peringkat 1.

**Perbandingan model** (dengan hybrid search, dinilai juri LLM)

| Model | Lokasi | Umum | Istilah persis | Total juri | Penolakan benar | Latensi |
|---|---|---|---|---|---|---|
| `qwen2.5:3b` (Ollama) | Lokal, RTX 4050 6 GB | 18/20 | 4/9 | **22/29 (76%)** | 5/5 | 1,2 dtk |
| `gemini-3.5-flash-lite` | Cloud, paket gratis | 20/20 | 5/9 | **25/29 (86%)** | 5/5 | 1,4 dtk |

Dari pertanyaan istilah yang gagal, 3 gagal di retrieval, sehingga tidak ada model yang bisa menjawabnya. Satu lagi, "Apa itu JKK?", ditolak oleh kedua model walaupun pasalnya ditemukan, karena dokumen hanya menyebut kepanjangan JKK tanpa penjelasan. Kegagalan pada pertanyaan umum adalah model lokal 3B yang menolak pertanyaan biaya internet (juga terjadi pada mode vektor saja, jadi bukan efek hybrid) dan salah menulis "1,5 (setengah) bulan".

### Catatan Metodologi

- **Penyetelan prompt berbasis data.** Prompt awal membuat `qwen2.5:3b` terlalu sering menolak (16/20 berdasarkan cek kata kunci). Setelah instruksi menjawab ditempatkan lebih dulu, penolakan dijadikan pilihan terakhir, dan format konteks disederhanakan, skornya naik menjadi 19–20/20 dalam tiga kali pengulangan.
- **Ambang hybrid diukur, bukan ditebak.** Skor BM25 mentah tidak bisa dijadikan ambang: pertanyaan yang harus ditolak ("mobil dinas", 5,5) dan yang harus dijawab ("iuran JHT", 6,9) skornya terlalu dekat. Yang dipakai adalah *cakupan*, yaitu porsi kata penting pertanyaan yang ada di potongan (dibobot IDF, skala 0-1). Pertanyaan di luar topik maksimal 0,17, pertanyaan istilah yang benar 1,0, dan ambangnya 0,8.
- **Kelemahan RRF ditangani.** Potongan yang juara di BM25 tapi tidak masuk daftar vektor sempat kalah oleh potongan yang "lumayan" di kedua daftar. Karena itu, potongan dengan cakupan minimal 0,8 didahulukan.
- **Kasus gagal tidak dibuang.** Pertanyaan yang masih gagal tetap ada di set uji supaya angkanya jujur.
- **Validasi juri.** Sebelum dipakai, juri diuji dengan 4 jawaban yang benar/salahnya sudah diketahui (benar, kontradiktif, angka salah, detail tambahan yang benar), dan keempatnya dinilai tepat.
- **Keterbatasan juri.** Juri juga menggunakan Gemini, sehingga ada potensi *self-preference bias* terhadap jawaban Gemini. Juri juga terkadang terlalu ketat soal kelengkapan jawaban.

## Teknologi

| Lapisan | Teknologi |
|---|---|
| API | FastAPI, Pydantic |
| Vector database | ChromaDB (cosine distance, HNSW) |
| Pencarian kata kunci | BM25 + Reciprocal Rank Fusion, tanpa library tambahan |
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` melalui fastembed (ONNX, CPU) |
| LLM | Ollama, Google Gemini, Anthropic Claude, OpenAI |
| Frontend | HTML, CSS, dan JavaScript tanpa framework (composer bergaya *liquid glass*, aksesibel lewat keyboard) |
| Evaluasi | Skrip Python + LLM-as-a-judge |

## Menjalankan Proyek

**Prasyarat:** Python 3.12, serta [Ollama](https://ollama.com) atau API key Gemini/Claude/OpenAI (opsional).

```powershell
git clone https://github.com/ryanmhildan/hybrid-rag-hr-assistant.git
cd hybrid-rag-hr-assistant
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env        # atur penyedia LLM dan API key
ollama pull qwen2.5:3b        # jika memakai model lokal

python -m app.ingest          # bangun vector database dari data/dokumen
uvicorn app.main:app --port 8000
```

Buka http://localhost:8000. Ganti peran (**Karyawan / Tim HR**) di kanan atas untuk menguji hak akses, pilih model di kotak input, dan gunakan **Tambah dokumen** (sebagai Tim HR) untuk menambah basis pengetahuan.

### Konfigurasi (`.env`)

| Variabel | Fungsi | Contoh |
|---|---|---|
| `PENYEDIA_AKTIF` | Penyedia yang dinyalakan | `ollama,gemini` |
| `LLM_PROVIDER` | Penyedia bawaan | `ollama` |
| `OLLAMA_MODEL` / `GEMINI_MODEL` / `CLAUDE_MODEL` / `OPENAI_MODEL` | Nama model tiap penyedia | `qwen2.5:3b` |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | API key | — |
| `JURI_PROVIDER` | Penyedia untuk penilaian LLM-as-a-judge | `gemini` |

### Evaluasi

```powershell
python -m eval.jalankan_eval                    # penyedia bawaan
python -m eval.jalankan_eval --penyedia gemini  # satu penyedia
python -m eval.jalankan_eval --semua            # bandingkan semua penyedia aktif
python -m eval.jalankan_eval --tanpa-juri       # lebih cepat, tanpa LLM-as-a-judge
```

## Struktur Proyek

```
hybrid-rag-hr-assistant/
├── app/
│   ├── config.py        # pengaturan: model embedding, ambang jarak, hak akses
│   ├── embedding.py     # teks → vektor
│   ├── ingest.py        # baca, chunking, simpan ke ChromaDB (penuh atau per file)
│   ├── bm25.py          # pencarian kata kunci BM25 + penggabungan RRF
│   ├── rag.py           # hybrid retrieval + filter akses + guardrail + prompt
│   ├── llm.py           # satu antarmuka untuk Ollama / Gemini / Claude / OpenAI
│   ├── main.py          # endpoint FastAPI: tanya, daftar model, unggah dokumen
│   └── static/          # halaman chat
├── data/dokumen/        # dokumen kebijakan HR (fiktif)
├── eval/
│   ├── pertanyaan_uji.json
│   ├── jalankan_eval.py
│   └── juri.py          # LLM-as-a-judge
└── docs/demo.jpg
```

## Keputusan Desain

| Keputusan | Alasan |
|---|---|
| Tanpa framework RAG (LangChain/LlamaIndex) | Setiap langkah terlihat jelas dan mudah diuji; dependensi lebih sedikit |
| Hybrid search, BM25 ditulis sendiri | Embedding lemah untuk singkatan dan istilah persis. BM25 ~60 baris, jadi rumusnya bisa dijelaskan dan tidak perlu dependensi |
| Chunking per pasal, bukan per jumlah karakter | Satu pasal berisi satu aturan utuh, sehingga aturan tidak terpotong di tengah |
| Filter akses di database, bukan lewat instruksi ke LLM | Instruksi bisa dibobol *prompt injection*; data yang tidak pernah dikirim tidak bisa bocor |
| Embedding lokal | Gratis, data tidak keluar, dan mendukung bahasa Indonesia |
| Abstraksi penyedia LLM | Tidak terkunci pada satu vendor; model bisa dibandingkan secara adil dengan eval yang sama |

## Keterbatasan dan Pengembangan Berikutnya

- [ ] Ambil peran dari autentikasi (JWT/SSO), bukan dari dropdown
- [ ] Riwayat percakapan (*multi-turn*)
- [x] *Hybrid search* (BM25 + vektor) untuk istilah persis
- [ ] *Reranker* (cross-encoder) dan normalisasi token (mis. "SP1" vs "SP 1") untuk 3 kasus istilah yang masih gagal
- [ ] Penyetelan prompt agar model mau menjawab pertanyaan kepanjangan istilah ("Apa itu JKK?")
- [ ] Audit log pertanyaan dan jawaban
- [ ] Juri LLM dari penyedia yang berbeda dengan model yang diuji
- [ ] Dukungan PDF hasil pindaian (OCR)
