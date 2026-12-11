"""Alan bazlı exact-match F1 ve Tesseract OCR karakter hata oranı (CER).

F1 (yer gerçeği OCR kelimeleri + kutuları üzerinde, makaledeki SROIE kurulumu):
  Her fiş ve alan için çıkarılan değer doğru değerle karşılaştırılır.
    - tahmin dolu ve doğru      -> TP
    - tahmin dolu ve yanlış     -> FP ve FN
    - tahmin boş, doğru dolu    -> FN
    - tahmin dolu, doğru boş    -> FP
  P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R); alan başına ve toplam (micro).
  Üç karşılaştırma raporlanır:
    normalized (ana metrik): büyük harf, tüm boşluklar yok sayılır; TOTAL'da RM/$ ve
                             binlik virgül iki tarafta da atılır.
    strict:                  büyük harf + boşluk tekilleştirme; temizlik yok.
    no_punct_diagnostic:     yalnızca tanı; noktalama da yok sayılır (makaleyle karşılaştırılmaz).
CER (--cer): Tesseract'ın görüntüden okuduğu metin, yer gerçeği metinle karşılaştırılır
  (büyük harf, boşluklar tek boşluğa indirilir). Satır sırası farkları da hataya yansır.

Kullanım:
  python evaluate.py --model keyword --split val
  python evaluate.py --oracle --split val            # doğru etiketlerle üst sınır
  python evaluate.py --model keyword --split test --cer
  python evaluate.py --model keyword --split val --ocr tesseract --min-conf 30   # uçtan uca
  python evaluate.py --model models/layoutlm_keyword_tesseract/best --split val --ocr tesseract --min-conf 0
Çıktı: results/<split>_<ad>.json  (tesseract modunda <ad>_tesseract_c<eşik>)
  <ad>: keyword | all | oracle_<etiket> | model klasörünün adı (sonu best ise bir üstü)
Uçtan uca mod ayrıca extract_fields biçiminde (tarih GG.AA.YYYY, toplam float) doğruluk verir.
"""
import argparse
import io
import json
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from common import load_config
from extract import fields_from_ocr
from fields import decode_fields, load_model, normalize_date, onehot_probs, parse_total, predict_word_probs
from layout_data import FIELDS

KEYS = [f.lower() for f in FIELDS]


def norm_strict(field, s):
    return " ".join((s or "").upper().split())


def norm_main(field, s):
    s = re.sub(r"\s+", "", (s or "").upper())
    if field == "total":
        s = s.replace("RM", "").replace("$", "").replace(",", "")
    return s


def norm_nopunct(field, s):
    """Yalnızca tanı amaçlı: harf ve rakam dışındaki her şey yok sayılır."""
    return re.sub(r"[^A-Z0-9]", "", norm_main(field, s))


def load_raw(raw_dir, ids):
    """id -> {"entities":..., "image": bytes, "text": [satırlar]}; yalnızca istenen fişler."""
    out = {}
    for f in raw_dir.rglob("*.parquet"):
        for row in pq.read_table(f).to_pylist():
            rid = row["image"]["path"].rsplit(".", 1)[0]
            if rid in ids:
                out[rid] = {"entities": row["objects"]["entities"], "image": row["image"]["bytes"],
                            "text": row["objects"]["text"]}
    return out


def f1_table(records, norm):
    table = {}
    for key in KEYS + ["all"]:
        tp = fp = fn = 0
        for r in records:
            for k in (KEYS if key == "all" else [key]):
                p, g = norm(k, r["pred"][k]), norm(k, r["gold"][k])
                if p and g and p == g:
                    tp += 1
                else:
                    fp += bool(p)
                    fn += bool(g)
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        table[key] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(P, 4), "recall": round(R, 4),
                      "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0}
    return table


def canonical_accuracy(records):
    """extract_fields'ın döndürdüğü biçimde doğruluk: tarih GG.AA.YYYY, toplam float olarak eşit mi.
    records: {"canonical": {...}, "gold": {...}} listesi. eval_ablation.py de bunu kullanır."""
    ok = {"date": 0, "total": 0}
    for r in records:
        ok["date"] += bool(r["gold"]["date"]) and r["canonical"]["date"] == normalize_date(r["gold"]["date"])
        gt = parse_total(r["gold"]["total"])
        ok["total"] += gt is not None and r["canonical"]["total"] is not None \
            and abs(r["canonical"]["total"] - gt) < 0.005
    return {k: round(v / len(records), 4) for k, v in ok.items()} if records else {}


def run_cer(raw, ids, tesseract_cmd):
    import jiwer
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    refs, hyps, per = [], [], []
    t0 = time.time()
    for n, rid in enumerate(ids, 1):
        img = Image.open(io.BytesIO(raw[rid]["image"])).convert("RGB")
        hyp = " ".join(pytesseract.image_to_string(img, lang="eng").upper().split())
        ref = " ".join(" ".join(raw[rid]["text"]).upper().split())
        refs.append(ref)
        hyps.append(hyp)
        per.append({"id": rid, "cer": round(jiwer.cer(ref, hyp), 4)})
        if n % 50 == 0:
            print(f"  OCR {n}/{len(ids)} ({time.time() - t0:.0f} sn)")
    return {"corpus_cer": round(jiwer.cer(refs, hyps), 4),
            "mean_receipt_cer": round(sum(p["cer"] for p in per) / len(per), 4),
            "seconds": round(time.time() - t0, 1), "per_receipt": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="keyword | all | model klasörü")
    ap.add_argument("--oracle", action="store_true", help="model yerine doğru BIO etiketleri")
    ap.add_argument("--labels", default="keyword",
                    help="oracle için etiket seti; klasörle verilen modelde gt modunun kelime kaynağı")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--cer", action="store_true", help="Tesseract CER de hesapla")
    ap.add_argument("--ocr", default="gt", choices=["gt", "tesseract"],
                    help="gt: yer gerçeği OCR (makale kurulumu); tesseract: data/ocr önbelleği ile "
                         "uçtan uca (extract_fields ile aynı kod yolu)")
    ap.add_argument("--min-conf", type=float, default=None, help="tesseract modunda güven eşiği")
    args = ap.parse_args()
    assert args.oracle or args.model, "--model ya da --oracle gerekli"
    assert not (args.oracle and args.ocr == "tesseract"), "oracle yalnızca yer gerçeği OCR ile"

    cfg = load_config()
    paths, tcfg = cfg["paths"], cfg["train"]
    if args.oracle:
        name, labels_dir, tok = f"oracle_{args.labels}", args.labels, None
    else:
        if args.model in ("keyword", "all"):
            mdir, name, labels_dir = paths["models_dir"] / f"layoutlm_{args.model}" / "best", args.model, args.model
        else:
            # klasör yolundan ad: models/layoutlm_keyword_tesseract/best -> layoutlm_keyword_tesseract
            mdir = Path(args.model).resolve()
            name = (mdir.parent if mdir.name == "best" else mdir).name
            labels_dir = args.labels  # gt modunda kelimeler bu etiket setinden okunur
        tok, model = load_model(mdir)

    if args.ocr == "tesseract":
        rows = [json.loads(l) for l in open(paths["ocr_dir"] / f"{args.split}.jsonl", encoding="utf-8")]
        min_conf = cfg["extract"]["min_conf"] if args.min_conf is None else args.min_conf
        name += f"_tesseract_c{min_conf:g}"
    else:
        rows = [json.loads(l) for l in open(paths["processed_dir"] / labels_dir / f"{args.split}.jsonl", encoding="utf-8")]
    raw = load_raw(paths["raw_dir"], {r["id"] for r in rows})

    records = []
    for r in rows:
        gold = {k: raw[r["id"]]["entities"].get(k) or "" for k in KEYS}
        if args.ocr == "tesseract":
            canon, pred = fields_from_ocr(r, tok, model, cfg, min_conf)
            records.append({"id": r["id"], "pred": pred, "canonical": canon, "gold": gold})
            continue
        if args.oracle:
            probs = onehot_probs(r["labels"])
        else:
            probs = predict_word_probs(r["words"], r["boxes"], r["width"], r["height"], tok, model,
                                       tcfg["max_len"], tcfg["stride"])
        dec = decode_fields(r["words"], probs)
        records.append({"id": r["id"], "pred": {k: dec[k][0] for k in KEYS},
                        "score": {k: round(dec[k][1], 4) for k in KEYS}, "gold": gold})

    result = {"name": name, "split": args.split, "ocr": args.ocr, "n_receipts": len(records),
              "f1_normalized": f1_table(records, norm_main), "f1_strict": f1_table(records, norm_strict),
              "f1_no_punct_diagnostic": f1_table(records, norm_nopunct)}
    result["errors"] = [{"id": r["id"], "field": k, "pred": r["pred"][k], "gold": r["gold"][k]}
                        for r in records for k in KEYS
                        if norm_main(k, r["pred"][k]) != norm_main(k, r["gold"][k])]
    if args.ocr == "tesseract":
        result["canonical_accuracy"] = canonical_accuracy(records)
    if args.cer:
        result["ocr_cer"] = run_cer(raw, [r["id"] for r in rows], cfg["tesseract_cmd"])

    paths["results_dir"].mkdir(parents=True, exist_ok=True)
    out = paths["results_dir"] / f"{args.split}_{name}.json"
    result["predictions"] = records
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"== {name} / {args.split} ({len(records)} fiş) -> {out}")
    print(f"{'alan':8s} {'F1 (normalized)':>16s} {'TP/FP/FN':>12s} {'F1 (strict)':>12s} {'F1 (noktalamasız*)':>19s}")
    for k in KEYS + ["all"]:
        a, b, c = result["f1_normalized"][k], result["f1_strict"][k], result["f1_no_punct_diagnostic"][k]
        print(f"{k:8s} {a['f1']:>16.4f} {a['tp']:>4d}/{a['fp']:>3d}/{a['fn']:>3d} {b['f1']:>12.4f} {c['f1']:>19.4f}")
    print("* yalnızca tanı amaçlı; ana metrik F1 (normalized)")
    print(f"hatalı alan sayısı: {len(result['errors'])}")
    if "canonical_accuracy" in result:
        c = result["canonical_accuracy"]
        print(f"extract_fields biçiminde doğruluk: tarih (GG.AA.YYYY) {c['date']:.4f} | toplam (float) {c['total']:.4f}")
    if args.cer:
        c = result["ocr_cer"]
        print(f"OCR CER: korpus {c['corpus_cer']:.4f} | fiş ortalaması {c['mean_receipt_cer']:.4f} | {c['seconds']} sn")


if __name__ == "__main__":
    main()
