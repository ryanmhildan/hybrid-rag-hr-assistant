# Asisten HR — RAG dengan Kontrol Akses Berbasis Peran

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Gemini%20%7C%20Claude%20%7C%20OpenAI-6E56CF)

Chatbot HR internal yang menjawab pertanyaan karyawan **hanya berdasarkan dokumen resmi perusahaan**, menyertakan sumber di setiap jawaban, dan **tidak pernah membocorkan dokumen rahasia** kepada pengguna yang tidak berhak.

![Demo Asisten HR](docs/demo.jpg)

*Karyawan bertanya soal uang dinas dan mendapat jawaban beserta sumbernya. Saat bertanya soal gaji manager (dokumen khusus HR), asisten menolak. Model AI bisa diganti langsung dari kotak input.*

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
- **Kontrol akses berbasis peran (RBAC).** Dokumen berlabel `akses: hr` disaring pada query vector database, sehingga tidak pernah masuk ke prompt untuk peran `karyawan`.
- **Guardrail dua lapis.**
  1. Jika jarak kemiripan potongan terdekat melebihi ambang batas, asisten langsung menolak tanpa memanggil LLM.
  2. Jika LLM menilai dokumen tidak memuat jawaban, ia membalas dengan kalimat penolakan baku.
- **Multi-provider LLM.** Ollama (lokal), Gemini, Claude, dan OpenAI melalui satu antarmuka (`app/llm.py`). Penyedia dipilih lewat `.env` atau menu model di kotak input.
- **Tambah dokumen dari antarmuka.** Tim HR bisa mengunggah `.md` atau `.pdf` (maks. 5 MB). Dokumen langsung dipotong, di-embed, dan bisa ditanyakan tanpa membangun ulang seluruh database. Peran karyawan ditolak di sisi server.
- **Tahan gangguan.** Penyedia tanpa API key otomatis jatuh ke mode tanpa AI. Batas kuota Gemini (HTTP 429) ditangani dengan *retry* otomatis.
- **Evaluasi otomatis.** 25 pertanyaan uji mengukur retrieval, kebocoran akses, ketepatan jawaban (termasuk penilaian LLM-as-a-judge), dan ketepatan penolakan.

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
        E2 --> R{Top-4 + filter akses<br/>di database}
        V --> R
        R -->|tidak ada yang relevan| T[Tolak tanpa LLM]
        R -->|potongan relevan| L[LLM<br/>Ollama · Gemini · Claude · OpenAI]
        L --> A[Jawaban + sumber]
    end
```

## Hasil Evaluasi

Dijalankan dengan `python -m eval.jalankan_eval --semua` pada 25 pertanyaan uji: 20 pertanyaan yang jawabannya ada di dokumen, dan 5 yang harus ditolak (2 di antaranya pertanyaan gaji dari peran karyawan).

**Retrieval dan keamanan** (tidak bergantung pada LLM)

| Metrik | Hasil |
|---|---|
| Retrieval hit@4 | **20/20 (100%)** |
| Potongan dokumen rahasia yang muncul untuk peran karyawan | **0** |

**Perbandingan model**

| Model | Lokasi | Cek kata kunci | Juri LLM | Penolakan benar | Latensi |
|---|---|---|---|---|---|
| `qwen2.5:3b` (Ollama) | Lokal, RTX 4050 6 GB | 20/20 | **16/20 (80%)** | 5/5 | 1,6 dtk |
| `gemini-3.5-flash-lite` | Cloud, paket gratis | 20/20 | **20/20 (100%)** | 5/5 | 2,8 dtk |

Cek kata kunci membuat kedua model tampak setara. Juri LLM menunjukkan perbedaannya: model lokal 3B menghasilkan 2 jawaban yang salah isi (misalnya menyebut potongan BPJS karyawan 5%, padahal 1%) dan 2 jawaban yang kurang lengkap.

### Catatan Metodologi

- **Penyetelan prompt berbasis data.** Prompt awal membuat `qwen2.5:3b` terlalu sering menolak (16/20 berdasarkan cek kata kunci). Setelah instruksi menjawab ditempatkan lebih dulu, penolakan dijadikan pilihan terakhir, dan format konteks disederhanakan, skornya naik menjadi 19–20/20 dalam tiga kali pengulangan.
- **Validasi juri.** Sebelum dipakai, juri diuji dengan 4 jawaban yang benar/salahnya sudah diketahui (benar, kontradiktif, angka salah, detail tambahan yang benar), dan keempatnya dinilai tepat.
- **Keterbatasan juri.** Juri juga menggunakan Gemini, sehingga ada potensi *self-preference bias* terhadap jawaban Gemini. Juri juga terkadang terlalu ketat soal kelengkapan jawaban.

## Teknologi

| Lapisan | Teknologi |
|---|---|
| API | FastAPI, Pydantic |
| Vector database | ChromaDB (cosine distance, HNSW) |
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` melalui fastembed (ONNX, CPU) |
| LLM | Ollama, Google Gemini, Anthropic Claude, OpenAI |
| Frontend | HTML, CSS, dan JavaScript tanpa framework (composer bergaya *liquid glass*, aksesibel lewat keyboard) |
| Evaluasi | Skrip Python + LLM-as-a-judge |

## Menjalankan Proyek

**Prasyarat:** Python 3.12, serta [Ollama](https://ollama.com) atau API key Gemini/Claude/OpenAI (opsional).

```powershell
git clone https://github.com/<username>/asisten-hr-rag.git
cd asisten-hr-rag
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
asisten-hr-rag/
├── app/
│   ├── config.py        # pengaturan: model embedding, ambang jarak, hak akses
│   ├── embedding.py     # teks → vektor
│   ├── ingest.py        # baca, chunking, simpan ke ChromaDB (penuh atau per file)
│   ├── rag.py           # retrieval + filter akses + guardrail + prompt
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
| Chunking per pasal, bukan per jumlah karakter | Satu pasal berisi satu aturan utuh, sehingga aturan tidak terpotong di tengah |
| Filter akses di database, bukan lewat instruksi ke LLM | Instruksi bisa dibobol *prompt injection*; data yang tidak pernah dikirim tidak bisa bocor |
| Embedding lokal | Gratis, data tidak keluar, dan mendukung bahasa Indonesia |
| Abstraksi penyedia LLM | Tidak terkunci pada satu vendor; model bisa dibandingkan secara adil dengan eval yang sama |

## Keterbatasan dan Pengembangan Berikutnya

- [ ] Ambil peran dari autentikasi (JWT/SSO), bukan dari dropdown
- [ ] Riwayat percakapan (*multi-turn*)
- [ ] *Hybrid search* (BM25 + vektor) untuk istilah persis seperti nomor pasal
- [ ] Audit log pertanyaan dan jawaban
- [ ] Juri LLM dari penyedia yang berbeda dengan model yang diuji
- [ ] Dukungan PDF hasil pindaian (OCR)
