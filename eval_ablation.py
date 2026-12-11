"""A0–A4 ablation değerlendirmesi (öneri Bölüm 2.7, Tablo 5): bir klasördeki fiş görüntülerinden
uçtan uca alan F1, OCR CER ve görüntü başına süre.

Her görüntü extract_fields ile aynı yoldan geçer: Tesseract (config extract.lang, paths.tessdata_dir)
-> LayoutLM (config extract.model_dir; bütün koşullarda aynı ağırlıklar) -> fields.decode_fields ->
tarih GG.AA.YYYY, toplam float. Koşullar yalnızca görüntü klasörüyle farklılaşır:
  A0 temiz, A1 bozuk, A2 hazır DocRes (3 görev sabit sıra), A3 hazır DocRes + sınıflandırıcı,
  A4 ince ayarlı DocRes + sınıflandırıcı.

Ölçütler (evaluate.py ile aynı kod):
  F1: alan bazlı exact-match, normalized karşılaştırma (evaluate.norm_main, evaluate.f1_table)
  canonical: tarih (GG.AA.YYYY) ve toplam (float) doğruluğu (evaluate.canonical_accuracy)
  CER: OCR kelimeleri (büyük harf, boşluklar tekilleştirilmiş) ile yer gerçeği metin; korpus CER
       = toplam düzenleme / toplam karakter (jiwer)
  süre: OCR + LayoutLM + çözümleme, sn/görüntü (ilk görüntü ısınma, ortalamaya katılmaz).
        Restorasyon süresi meta dosyasındaki restore_seconds sütunundan eklenir (varsa).

Girdi:
  --images klasörü: <fiş id>.jpg|.jpeg|.png (ör. X51005268262.jpg). Bölmede olmayan id'ler atlanır.
  --meta (isteğe bağlı) CSV: id,type,severity[,restore_seconds]
        type: blur | low_light | shadow | blur+shadow ...   severity: hafif | orta | ağır
        Bütün koşullar (A0 dahil) AYNI meta dosyasıyla çalıştırılmalı; yoksa şiddet kırılımı eksik kalır.
        restore_seconds yalnızca A2–A4'te: o görüntünün DocRes (ve sınıflandırıcı) süresi.
Kullanım:
  python eval_ablation.py --cond A1 --images <klasör> --meta <meta.csv> --split val
  python eval_ablation.py --summary --split val          # bütün koşullar tek tabloda + Hedef 4-6
Test kümesi yalnızca --allow-test ile çalışır (kullanıcı onayı gerekir).
Çıktı: results/ablation/<split>_<koşul>.json
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import jiwer
import pytesseract
import torch
from PIL import Image, ImageOps

from common import ROOT, load_config
from evaluate import KEYS, canonical_accuracy, f1_table, load_raw, norm_main
from extract import fields_from_ocr
from fields import load_model
from run_ocr import ocr_words

CONDS = ["A0", "A1", "A2", "A3", "A4"]
EXTS = (".jpg", ".jpeg", ".png")


def norm_text(s):
    return " ".join(s.upper().split())


def load_meta(path):
    if not path:
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def summarize(records):
    """Bir grup fiş için F1, canonical doğruluk, korpus CER ve ortalama süre."""
    if not records:
        return {"n": 0}
    edits = sum(r["cer"] * r["ref_len"] for r in records)
    chars = sum(r["ref_len"] for r in records)
    timed = [r["seconds"] for r in records if not r.get("warmup")]
    f1 = f1_table(records, norm_main)
    return {"n": len(records),
            "f1": {k: f1[k]["f1"] for k in KEYS + ["all"]},
            "tp_fp_fn": [f1["all"]["tp"], f1["all"]["fp"], f1["all"]["fn"]],
            "canonical_accuracy": canonical_accuracy(records),
            "cer": round(edits / chars, 4) if chars else None,
            "sec_per_image": round(sum(timed) / len(timed), 3) if timed else None}


def run_condition(args, cfg):
    paths = cfg["paths"]
    ids = json.loads(paths["splits"].read_text(encoding="utf-8"))[args.split]
    files = {p.stem: p for p in Path(args.images).iterdir() if p.suffix.lower() in EXTS}
    use = [i for i in ids if i in files][: args.limit or None]
    outside = sorted(set(files) - set(ids))
    missing = [i for i in ids if i not in files]
    print(f"{args.cond} / {args.split}: {len(use)} görüntü | bölmede olup klasörde olmayan {len(missing)} | "
          f"bölme dışı (atlandı) {len(outside)}")
    assert use, "klasörde bu bölmeye ait görüntü yok"

    meta = load_meta(args.meta)
    raw = load_raw(paths["raw_dir"], set(use))
    pytesseract.pytesseract.tesseract_cmd = cfg["tesseract_cmd"]
    model_dir = ROOT / cfg["extract"]["model_dir"]
    tok, model = load_model(model_dir)
    lang, tessdata = cfg["extract"].get("lang", "eng"), paths.get("tessdata_dir")

    records, t_start = [], time.time()
    for n, rid in enumerate(use):
        img = ImageOps.exif_transpose(Image.open(files[rid])).convert("RGB")
        t0 = time.perf_counter()
        ocr = {"width": img.width, "height": img.height, **ocr_words(img, lang, tessdata)}
        canon, pred = fields_from_ocr(ocr, tok, model, cfg)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        m = meta.get(rid, {})
        sec += float(m.get("restore_seconds") or 0)
        ref = norm_text(" ".join(raw[rid]["text"]))
        hyp = norm_text(" ".join(ocr["words"]))
        records.append({"id": rid, "type": m.get("type", "-"), "severity": m.get("severity", "-"),
                        "pred": pred, "canonical": canon,
                        "gold": {k: raw[rid]["entities"].get(k) or "" for k in KEYS},
                        "cer": round(jiwer.cer(ref, hyp), 4) if hyp else 1.0, "ref_len": len(ref),
                        "n_words": len(ocr["words"]), "seconds": round(sec, 3), "warmup": n == 0})
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(use)} ({time.time() - t_start:.0f} sn)")

    groups = {"by_severity": defaultdict(list), "by_type": defaultdict(list)}
    for r in records:
        groups["by_severity"][r["severity"]].append(r)
        groups["by_type"][r["type"]].append(r)
    img_dir = Path(args.images).resolve()   # proje dışındaysa yalnızca klasör adı (kişisel yol depoya girmesin)
    img_dir = img_dir.relative_to(ROOT).as_posix() if img_dir.is_relative_to(ROOT) else img_dir.name
    result = {"cond": args.cond, "split": args.split, "images": img_dir,
              "model_dir": model_dir.relative_to(ROOT).as_posix(), "lang": lang, "missing": missing,
              "overall": summarize(records),
              **{g: {k: summarize(v) for k, v in sorted(d.items())} for g, d in groups.items()},
              "records": records}

    out = paths["results_dir"] / "ablation" / f"{args.split}_{args.cond}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    o = result["overall"]
    print(f"== {args.cond} -> {out}")
    print("F1: " + " | ".join(f"{k} {o['f1'][k]:.4f}" for k in KEYS + ["all"]))
    print(f"CER {o['cer']:.4f} | {o['sec_per_image']} sn/görüntü | canonical {o['canonical_accuracy']}")
    for g in ("by_severity", "by_type"):
        if len(result[g]) > 1 or "-" not in result[g]:
            for k, s in result[g].items():
                print(f"  {g[3:]:8s} {k:14s} n={s['n']:>3d}  F1 {s['f1']['all']:.4f}  CER {s['cer']:.4f}")


def summary(split, cfg):
    d = cfg["paths"]["results_dir"] / "ablation"
    res = {c: json.loads((d / f"{split}_{c}.json").read_text(encoding="utf-8"))
           for c in CONDS if (d / f"{split}_{c}.json").exists()}
    assert res, f"{d} içinde {split} sonucu yok"
    print(f"{'koşul':5s} {'n':>4s} " + " ".join(f"{k:>8s}" for k in KEYS + ["all"]) + f" {'CER':>7s} {'sn':>6s}")
    for c, r in res.items():
        o = r["overall"]
        print(f"{c:5s} {o['n']:>4d} " + " ".join(f"{o['f1'][k]:>8.4f}" for k in KEYS + ["all"])
              + f" {o['cer']:>7.4f} {o['sec_per_image']:>6.2f}")
    order = {s: i for i, s in enumerate(["-", "hafif", "orta", "ağır", "light", "medium", "heavy"])}
    sev = sorted({s for r in res.values() for s in r["by_severity"]}, key=lambda s: (order.get(s, 99), s))
    if sev != ["-"]:
        print("\nşiddete göre F1 (all) / CER")
        print(f"{'koşul':5s} " + " ".join(f"{s:>16s}" for s in sev))
        for c, r in res.items():
            cells = [r["by_severity"].get(s) for s in sev]
            print(f"{c:5s} " + " ".join(f"{x['f1']['all']:>7.4f} / {x['cer']:.4f}" if x else f"{'-':>16s}" for x in cells))

    # Tablo 2 hedefleri (eşikler öneriden)
    def pair(a, b):
        return (res[a], res[b]) if a in res and b in res else None
    print()
    if p := pair("A1", "A2"):
        heavy = [s for s in sev if s.lower() in ("orta", "ağır", "agir", "medium", "heavy")] or ["-"]
        for s in heavy:
            x = p[0]["overall"] if s == "-" else p[0]["by_severity"][s]
            y = p[1]["overall"] if s == "-" else p[1]["by_severity"][s]
            df, dc = y["f1"]["all"] - x["f1"]["all"], y["cer"] - x["cer"]
            ok = df >= 0.05 and dc < 0
            print(f"Hedef 4 (H1, A2-A1) [{s}]: F1 {df:+.4f}, CER {dc:+.4f} -> {'SAĞLANDI' if ok else 'sağlanmadı'}"
                  " (eşik: F1 ≥ +0.05 ve CER azalır)")
    if p := pair("A2", "A3"):
        df = p[1]["overall"]["f1"]["all"] - p[0]["overall"]["f1"]["all"]
        dt = 1 - p[1]["overall"]["sec_per_image"] / p[0]["overall"]["sec_per_image"]
        ok = df >= -0.01 and dt >= 0.25
        print(f"Hedef 5 (H2, A3-A2): F1 {df:+.4f}, süre %{dt * 100:.1f} kısa -> {'SAĞLANDI' if ok else 'sağlanmadı'}"
              " (eşik: F1 düşüşü ≤ 0.01, süre ≥ %25 kısa; süreye restore_seconds dahil olmalı)")
    if p := pair("A3", "A4"):
        df = p[1]["overall"]["f1"]["all"] - p[0]["overall"]["f1"]["all"]
        print(f"Hedef 6 (H3, A4-A3): F1 {df:+.4f} (PSNR/SSIM restorasyon tarafında ölçülür; üçü de artmalı)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=CONDS)
    ap.add_argument("--images", help="koşulun görüntü klasörü")
    ap.add_argument("--meta", help="id,type,severity[,restore_seconds] CSV")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için ilk n görüntü")
    ap.add_argument("--summary", action="store_true", help="kaydedilmiş koşulları tek tabloda göster")
    ap.add_argument("--allow-test", action="store_true", help="test kümesine dokunmak için açık onay")
    args = ap.parse_args()
    cfg = load_config()
    if args.summary:
        return summary(args.split, cfg)
    assert args.cond and args.images, "--cond ve --images gerekli"
    assert args.split != "test" or args.allow_test, "test kümesi yalnızca --allow-test ile (onay gerekir)"
    run_condition(args, cfg)


if __name__ == "__main__":
    main()
