"""CLI admin knowledge base (tidak diekspos ke publik).

    python -m tools.kb list
    python -m tools.kb docs [--koleksi ugm]
    python -m tools.kb ingest FILE_ATAU_FOLDER... [--category peraturan] [--no-index]
    python -m tools.kb rebuild [--full]
    python -m tools.kb rechunk [--dry-run]     proses ulang PDF di files/ setelah aturan cleaning/chunking berubah
    python -m tools.kb delete DOC_ID [--no-index]
    python -m tools.kb pindah DOC_ID --ke fakultas/mipa   pindahkan dokumen ke koleksi lain (+ bangun ulang indeks),
                                                          mis. --ke prodi/mipa/ilmu-komputer
    python -m tools.kb salin DOC_ID --ke prodi/...         salin dokumen (mis. panduan departemen ke tiap prodinya);
                                                          pencarian hanya mengambil satu salinan
    python -m tools.kb ask "pertanyaan" [--no-generate]

Koleksi: tanpa opsi = dokumen universitas (data/kb/ugm). Untuk dokumen khusus fakultas pakai
--fakultas SLUG (slug dari data/fakultas.yaml), mis.:

    python -m tools.kb --fakultas teknik ingest panduan_akademik_ft.pdf --category peraturan

Dokumen yang hanya berlaku untuk satu program studi (panduan magang prodi, kurikulum prodi, ...): tambahkan
--prodi SLUG_PRODI (slug = nama prodi huruf kecil dengan '-', mis. ilmu-komputer). Koleksinya
(prodi/<fakultas>/<prodi>) dibuat otomatis:

    python -m tools.kb --fakultas mipa --prodi ilmu-komputer ingest panduan_magang.pdf --category lainnya

`ask` tanpa opsi mencari seperti web tanpa fakultas terpilih (universitas + semua fakultas + semua prodi);
dengan --fakultas [--prodi]: seperti web dengan fakultas [dan prodi] itu; dengan --koleksi: hanya koleksi itu.

Setelah menambah/menghapus dokumen, deploy ulang folder data/kb/ agar server publik ikut berubah.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from rag.ingest import ingest_paths, rechunk_pdfs
from rag.service import RAGService
from rag.timing import StageTimer


def cmd_list(svc: RAGService, a) -> None:
    for st in svc.collections():
        idx = st["index"] or {}
        stale = " (indeks perlu dibangun ulang: python -m tools.kb rebuild)" if st["index_stale"] else ""
        print(f"- {st['name']}: {st['n_documents']} dokumen, {st['n_chunks']} chunk, "
              f"indeks={idx.get('n_chunks', 0)} chunk{stale}")


def cmd_docs(svc: RAGService, a) -> None:
    kb = svc.kb(a.koleksi)
    for d in kb.list_documents():
        berkas = "PDF" if (d.get("file_path") or "").lower().endswith(".pdf") else ("berkas" if d.get("file_path") else "-")
        print(f"{d['id']:>5}  [{d['category'] or '-':<10}] {d['title']}  ({d['n_chunks']} chunk, {berkas})  "
              f"{d['source_url'] or ''}")


def cmd_ingest(svc: RAGService, a) -> None:
    kb = svc.ensure_collection(a.koleksi) if svc.is_public_collection(a.koleksi) else svc.kb(a.koleksi)
    res = ingest_paths(kb, a.paths, chunk_cfg=svc.chunk_cfg, category=a.category, log_fn=print)
    print(f"Ingest: {res['ok']}/{res['files']} file, {res['n_chunks']} chunk")
    if not a.no_index:
        meta = svc.rebuild(a.koleksi, log_fn=print)
        print(f"Indeks: {meta['n_chunks']} chunk")


def cmd_rebuild(svc: RAGService, a) -> None:
    meta = svc.rebuild(a.koleksi, full=a.full, log_fn=print)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_rechunk(svc: RAGService, a) -> None:
    res = rechunk_pdfs(svc.kb(a.koleksi), chunk_cfg=svc.chunk_cfg, dry_run=a.dry_run, log_fn=print)
    print(f"{len(res['changed'])} dokumen {'akan ' if a.dry_run else ''}diproses ulang")
    if res["changed"] and not a.dry_run:
        meta = svc.rebuild(a.koleksi, log_fn=print)
        print(f"Indeks: {meta['n_chunks']} chunk")


def cmd_delete(svc: RAGService, a) -> None:
    n = svc.kb(a.koleksi).delete_document(a.doc_id)
    print(f"{n} chunk dihapus")
    if not a.no_index:
        svc.rebuild(a.koleksi, log_fn=print)


def cmd_pindah(svc: RAGService, a, copy: bool = False) -> None:
    src = svc.kb(a.koleksi)
    if not svc.is_public_collection(a.ke):
        raise SystemExit(f"koleksi tujuan '{a.ke}' tidak dikenal (pakai 'ugm', 'fakultas/<slug>' atau "
                         "'prodi/<slug>/<prodi>')")
    dst = svc.ensure_collection(a.ke)
    doc = src.get_document(a.doc_id)
    if doc is None:
        raise SystemExit(f"dokumen {a.doc_id} tidak ada di koleksi '{src.name}' (lihat: python -m tools.kb docs)")
    new_id = (src.copy_document if copy else src.move_document)(a.doc_id, dst)
    arrow = "=salin=>" if copy else "->"
    print(f"'{doc['title']}' ({doc['n_chunks']} chunk): {src.name}#{a.doc_id} {arrow} {dst.name}#{new_id}")
    if not a.no_index:
        for name in ((dst.name,) if copy else (src.name, dst.name)):
            meta = svc.rebuild(name, log_fn=print)
            print(f"Indeks {name}: {meta['n_chunks']} chunk")


def cmd_ask(svc: RAGService, a) -> None:
    cols = [a.koleksi] if a.koleksi_given else svc.scope(a.fakultas, a.prodi)
    focus = svc.prodi_focus(a.fakultas, a.prodi)
    if a.no_generate:
        timer = StageTimer()
        hits = svc.retrieve(a.question, cols, timer, focus)
        ctx = svc.select_context(hits, focus)
        for i, h in enumerate(ctx, 1):
            print(f"[{i}] {h['title']} (hlm {h['page_start']}) skor={h['rerank_score']}  {h['kb']}#{h['chunk_id']}")
        print(f"\n{len(ctx)} konteks lolos ambang dari {len(hits)} kandidat; waktu(ms)={timer.as_dict(1)}")
        return

    async def run() -> None:
        async for ev in svc.answer_stream(a.question, collections=cols, prodi=focus):
            if ev["type"] == "meta":
                print("Sumber:")
                for s in ev["sources"]:
                    where = f" — {s['fakultas']}" if s.get("fakultas") else ""
                    print(f"  [{s['n']}] {s['title']}{where} (hlm {s['page_start']}) skor={s['score']}")
                print("\nJawaban:")
            elif ev["type"] == "wait":
                print(f"({ev['message']})", flush=True)
            elif ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "done":
                print(f"\n\nTotal {ev['total_ms']:.0f} ms, tahap(ms)={ev['timings_ms']}, llm={ev['llm']}")
            elif ev["type"] == "error":
                print(f"ERROR: {ev['message']}")
        await svc.close()

    asyncio.run(run())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--koleksi", default=None, help="nama koleksi (default: kb.default_collection), mis. fakultas/teknik")
    ap.add_argument("--fakultas", default=None, help="slug fakultas (data/fakultas.yaml) = koleksi fakultas/SLUG")
    ap.add_argument("--prodi", default=None, help="slug prodi di fakultas itu = koleksi prodi/FAKULTAS/SLUG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("docs")
    p = sub.add_parser("ingest"); p.add_argument("paths", nargs="+"); p.add_argument("--category"); p.add_argument("--no-index", action="store_true")
    p = sub.add_parser("rebuild"); p.add_argument("--full", action="store_true")
    p = sub.add_parser("rechunk"); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("delete"); p.add_argument("doc_id", type=int); p.add_argument("--no-index", action="store_true")
    p = sub.add_parser("pindah"); p.add_argument("doc_id", type=int); p.add_argument("--ke", required=True, help="koleksi tujuan, mis. fakultas/mipa"); p.add_argument("--no-index", action="store_true")
    p = sub.add_parser("salin"); p.add_argument("doc_id", type=int); p.add_argument("--ke", required=True, help="koleksi tujuan, mis. prodi/sekolah-vokasi/teknologi-rekayasa-internet"); p.add_argument("--no-index", action="store_true")
    p = sub.add_parser("ask"); p.add_argument("question"); p.add_argument("--no-generate", action="store_true")
    a = ap.parse_args(argv)
    if a.koleksi and a.fakultas:
        ap.error("pilih salah satu: --koleksi atau --fakultas")
    svc = RAGService()
    if a.fakultas and a.fakultas not in {f["slug"] for f in svc.fakultas}:
        ap.error(f"fakultas '{a.fakultas}' tidak ada di data/fakultas.yaml")
    if a.prodi:
        try:
            prodi_kb = svc.prodi_focus(a.fakultas, a.prodi).collection
        except ValueError as exc:
            ap.error(f"--prodi {a.prodi}: {exc} (slug prodi: lihat /api/fakultas)")
    a.koleksi_given = bool(a.koleksi)
    a.koleksi = a.koleksi or (prodi_kb if a.prodi else f"fakultas/{a.fakultas}" if a.fakultas else svc.default_collection)
    {"list": cmd_list, "docs": cmd_docs, "ingest": cmd_ingest, "rebuild": cmd_rebuild, "rechunk": cmd_rechunk,
     "delete": cmd_delete, "pindah": cmd_pindah, "salin": lambda s, x: cmd_pindah(s, x, copy=True),
     "ask": cmd_ask}[a.cmd](svc, a)


if __name__ == "__main__":
    main()
