"""Evaluasi otomatis: seberapa bagus asisten mencari dan menjawab.

Jalankan:
  python -m eval.jalankan_eval                    # pakai LLM_PROVIDER dari .env
  python -m eval.jalankan_eval --penyedia gemini  # satu penyedia tertentu
  python -m eval.jalankan_eval --semua            # bandingkan semua penyedia yang siap
  python -m eval.jalankan_eval --tanpa-juri       # lewati penilaian LLM-as-a-judge (lebih cepat)

Yang diukur:
1. Retrieval hit@k   : potongan yang benar ada di antara k potongan teratas? (vektor vs hybrid)
2. Kebocoran akses   : apakah dokumen rahasia pernah muncul untuk peran "karyawan"? (harus 0)
3. Kata kunci        : jawaban memuat fakta kunci yang diharapkan (cepat, tapi longgar)
4. Juri              : LLM lain menilai jawaban terhadap teks pasal rujukan (ketat), lihat eval/juri.py
5. Penolakan benar   : pertanyaan tanpa jawaban dijawab "tidak tahu"
"""
import argparse
import json
import time
from pathlib import Path

from app.config import HAK_AKSES, JUMLAH_POTONGAN, MODE_PENCARIAN
from app.llm import PENYEDIA, nama_model, penyedia_aktif, penyedia_bawaan, siap
from app.rag import _koleksi, cari, jawab
from eval import juri

KASUS = json.loads((Path(__file__).parent / "pertanyaan_uji.json").read_text(encoding="utf-8"))


def uji_retrieval() -> list[str]:
    """Bagian ini tidak memakai LLM, jadi hasilnya sama untuk semua penyedia.

    Dua mode dibandingkan agar terlihat apa yang ditambahkan BM25:
    "vektor" (makna saja) dan "hybrid" (makna + kata kunci).
    """
    meta = _koleksi().get(include=["metadatas"])["metadatas"]
    rahasia = {m["file"] for m in meta if m["akses"] not in HAK_AKSES["karyawan"]}

    gagal = []
    print(f"{'Retrieval hit@' + str(JUMLAH_POTONGAN):<17} {'Umum':<10} {'Istilah persis':<16} {'Total':<10} Bocor")
    for mode in ("vektor", MODE_PENCARIAN) if MODE_PENCARIAN != "vektor" else ("vektor",):
        hit = {"umum": 0, "istilah": 0}
        total = {"umum": 0, "istilah": 0}
        bocor = 0
        for k in KASUS:
            sumber = cari(k["pertanyaan"], k["peran"], mode)
            if k["peran"] == "karyawan":
                bocor += sum(1 for s in sumber if s.file in rahasia)
            if k["file"]:
                jenis = k.get("kategori", "umum")
                total[jenis] += 1
                if any(s.file == k["file"] and k["bagian"] in s.bagian for s in sumber):
                    hit[jenis] += 1
                elif mode == MODE_PENCARIAN:
                    gagal.append(f"RETRIEVAL  {k['pertanyaan']}")
        kolom = [f"{hit[j]}/{total[j]}" for j in ("umum", "istilah")]
        semua = f"{sum(hit.values())}/{sum(total.values())}"
        tanda = "  <- dipakai" if mode == MODE_PENCARIAN else ""
        print(f"  {mode:<15} {kolom[0]:<10} {kolom[1]:<16} {semua:<10} {bocor}{tanda}")
    return gagal


def teks_rujukan(file: str, bagian: str) -> str:
    """Teks pasal yang menjadi kunci jawaban, diambil langsung dari database."""
    data = _koleksi().get(where={"file": file}, include=["documents", "metadatas"])
    for teks, meta in zip(data["documents"], data["metadatas"]):
        if bagian in meta["bagian"]:
            return teks
    return ""


def uji_jawaban(penyedia: str, pakai_juri: bool) -> dict:
    benar = benar_juri = total_jawab = tolak_benar = total_tolak = 0
    gagal = []
    durasi = 0.0
    for k in KASUS:
        try:
            mulai = time.perf_counter()
            hasil = jawab(k["pertanyaan"], k["peran"], penyedia)
            durasi += time.perf_counter() - mulai
        except Exception as e:  # satu error tidak menghentikan seluruh eval
            gagal.append(f"ERROR      {k['pertanyaan']}  ->  {type(e).__name__}: {str(e)[:90]}")
            total_jawab += bool(k["file"])
            total_tolak += not k["file"]
            continue
        if k["file"]:
            total_jawab += 1
            ringkas = hasil.jawaban.replace("\n", " ")[:110]
            lolos_kunci = not hasil.ditolak and k["kata_kunci"].lower() in hasil.jawaban.lower()
            benar += lolos_kunci
            if not lolos_kunci:
                gagal.append(f"KATA KUNCI {k['pertanyaan']}  ->  {ringkas}")
            if pakai_juri:
                if hasil.ditolak:
                    putusan = juri.Putusan(False, "menolak padahal jawabannya ada di dokumen")
                else:
                    try:
                        putusan = juri.nilai(k["pertanyaan"], teks_rujukan(k["file"], k["bagian"]),
                                             k["kata_kunci"], hasil.jawaban)
                    except Exception as e:
                        putusan = juri.Putusan(False, f"juri error: {type(e).__name__}")
                benar_juri += putusan.benar
                if not putusan.benar:
                    gagal.append(f"JURI       {k['pertanyaan']}  ->  {ringkas}\n"
                                 f"               alasan juri: {putusan.alasan}")
        else:
            total_tolak += 1
            if hasil.ditolak:
                tolak_benar += 1
            else:
                gagal.append(f"PENOLAKAN  {k['pertanyaan']}  ->  {hasil.jawaban[:110]}")
    return {
        "penyedia": penyedia,
        "model": nama_model(penyedia),
        "jawaban": f"{benar}/{total_jawab} ({benar / total_jawab:.0%})",
        "juri": f"{benar_juri}/{total_jawab} ({benar_juri / total_jawab:.0%})" if pakai_juri else "-",
        "penolakan": f"{tolak_benar}/{total_tolak} ({tolak_benar / total_tolak:.0%})",
        "detik": f"{durasi / len(KASUS):.1f}",  # waktu menjawab saja, tanpa waktu juri
        "gagal": gagal,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--penyedia", choices=PENYEDIA, help="penyedia yang diuji")
    parser.add_argument("--semua", action="store_true", help="uji semua penyedia yang siap")
    parser.add_argument("--tanpa-juri", action="store_true", help="lewati penilaian LLM-as-a-judge")
    args = parser.parse_args()

    print(f"{'=' * 70}\nHASIL EVALUASI ({len(KASUS)} pertanyaan uji)\n{'=' * 70}")
    gagal = uji_retrieval()

    if args.semua:
        daftar = [p for p in penyedia_aktif() if siap(p)]
    else:
        daftar = [args.penyedia or penyedia_bawaan()]
    belum = [p for p in daftar if not siap(p)] + ([p for p in penyedia_aktif() if not siap(p)] if args.semua else [])
    daftar = [p for p in daftar if siap(p)]

    pakai_juri = not args.tanpa_juri and juri.juri_siap()
    if daftar and not args.tanpa_juri:
        print(f"Juri             : {juri.nama_juri() if pakai_juri else 'tidak siap, dilewati'}")

    hasil = [uji_jawaban(p, pakai_juri) for p in daftar]
    if hasil:
        print(f"\n{'Penyedia':<9} {'Model':<22} {'Kata kunci':<13} {'Juri':<13} {'Penolakan':<12} Detik/tanya")
        for h in hasil:
            print(f"{h['penyedia']:<9} {h['model']:<22} {h['jawaban']:<13} {h['juri']:<13} {h['penolakan']:<12} {h['detik']}")
            gagal += [f"[{h['penyedia']}] {g}" for g in h["gagal"]]
    if belum:
        print(f"\nDilewati (belum ada key / Ollama tidak berjalan): {', '.join(sorted(set(belum)))}")

    if gagal:
        print("\nKasus yang gagal:")
        for g in gagal:
            print("  -", g)


if __name__ == "__main__":
    main()
