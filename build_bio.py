"""OCR kelimelerinden kelime bazlı BIO etiketleri üretir.

Kelime kaynağı (2. argüman):
  gt (varsayılan): yer gerçeği OCR satırları (makaledeki kurulum); train/val/test yazılır.
  tesseract:       run_ocr.py önbelleği data/ocr/<split>.jsonl; alan değerleri parquet'ten
                   id ile alınır. Yalnızca train/val yazılır (test bilerek üretilmez).
1. (gt) Her satır kutusu (dörtgen) eksen hizalı dikdörtgene çevrilir, satır boşluklardan
   kelimelere bölünür, kutu kelimelerin karakter konumuna göre orantılı paylaştırılır.
   (tesseract) Kelime ve kutular olduğu gibi kullanılır.
2. Her alan değeri (COMPANY, DATE, ADDRESS, TOTAL) fişin birleşik metninde aranır:
   önce tam eşleşme (sayı/harf sınırına dikkat ederek), olmazsa rapidfuzz ile bulanık.
   DATE'in tüm tam eşleşmeleri, COMPANY ve ADDRESS'in ilki etiketlenir.
   TOTAL birden çok yerde geçerse bio.total_label'a göre: 'all' hepsini, 'keyword' ise
   aynı satırda solundaki ya da sütunda üstündeki en yakın anahtar kelimeye göre
   tek yeri etiketler (pick_total).
3. Eşleşen kelimelere B-/I- verilir, diğerleri O.

Çıktılar (<ad> = <total_label>, tesseract kaynağında <total_label>_tesseract):
  data/processed/<ad>/{train,val[,test]}.jsonl -> id, width, height, words, boxes(piksel), labels
  reports/bio_report_<ad>.json  -> sayılar, eşleşmeyenler, bulanık eşleşmeler, TOTAL seçimleri
  reports/bio_unmatched.txt (gt) / bio_unmatched_<ad>.txt (tesseract) -> eşleşmeyenler
Kullanım: python build_bio.py [keyword|all] [gt|tesseract]
          (1. argüman verilmezse config.yaml'daki bio.total_label; 2. verilmezse gt)
"""
import sys
import io
import json
import re
from collections import Counter

import pyarrow.parquet as pq
from PIL import Image
from rapidfuzz import fuzz

from common import load_config

FIELD_KEYS = {"COMPANY": "company", "DATE": "date", "ADDRESS": "address", "TOTAL": "total"}
ORDER = ["ADDRESS", "COMPANY", "DATE", "TOTAL"]  # uzun alanlar önce, çakışmada ilk gelen kalır
LABEL_ALL = {"DATE"}                             # bu alanların tüm tam eşleşmeleri etiketlenir
# Tam eşleşmede değerin önünde/arkasında olmaması gereken karakter (ör. 9.00 ≠ 19.00 içindeki)
BOUNDS = {"TOTAL": (r"[\d.]", r"\d"), "DATE": (r"\d", r"\d")}
DEFAULT_BOUND = (r"[A-Z0-9]", r"[A-Z0-9]")


def norm(s):
    return " ".join((s or "").upper().split())


def line_words(texts, bboxes):
    """Satırları kelimelere böler; her kelimeye orantılı [x0, y0, x1, y1] kutu verir."""
    words, boxes = [], []
    for text, (xs, ys) in zip(texts, bboxes):
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        n = max(len(text), 1)
        for m in re.finditer(r"\S+", text):
            words.append(m.group())
            boxes.append([round(x0 + (x1 - x0) * m.start() / n), y0,
                          round(x0 + (x1 - x0) * m.end() / n), y1])
    return words, boxes


def exact_spans(text, value, field):
    pre, post = BOUNDS.get(field, DEFAULT_BOUND)
    pat = rf"(?<!{pre}){re.escape(value)}(?!{post})"
    return [(m.start(), m.end()) for m in re.finditer(pat, text)]


def words_in_span(starts, ends, span, min_cover):
    """Karakter aralığıyla örtüşen kelimelerin indeksleri (kelimenin en az min_cover kadarı)."""
    a, b = span
    out = []
    for i, (s, e) in enumerate(zip(starts, ends)):
        ov = min(e, b) - max(s, a)
        if ov > 0 and ov >= min_cover * (e - s):
            out.append(i)
    return out


def keyword_kind(word, pos, neg):
    w = re.sub(r"[^A-Z]", "", word.upper())
    return "pos" if w in pos else "neg" if w in neg else None


def context_words(i, boxes, lookback):
    """i. kelimenin bağlamı: önce aynı satırda solundakiler (yakından uzağa),
    sonra hemen üstündeki, aynı sütunda duran kelimeler (sütun başlığı düzeni)."""
    x0, y0, x1, y1 = boxes[i]
    h = max(y1 - y0, 1)
    row, above = [], []
    for j, (a0, b0, a1, b1) in enumerate(boxes):
        if j == i:
            continue
        y_ov = min(y1, b1) - max(y0, b0)
        if y_ov >= 0.5 * min(h, b1 - b0) and a1 <= x0 + 0.1 * h:
            row.append((x0 - a1, j))
        elif b1 <= y0 + 0.1 * h and y0 - b1 < 3 * h and min(x1, a1) - max(x0, a0) > 0:
            above.append((y0 - b1, j))
    return [j for _, j in sorted(row)[:lookback]] + [j for _, j in sorted(above)[:2]]


def pick_total(spans, words, boxes, starts, ends, bio):
    """Birden çok TOTAL geçişinden birini seçer.

    Her geçişin bağlamına (context_words) yakından uzağa bakılır; ilk rastlanan anahtar
    kelime pozitifse (TOTAL, NETT...) geçiş aday olur, negatifse (CASH, SUBTOTAL...) elenir.
    Sıra: son pozitif > son nötr > en son geçiş. Dönüş: (span, nasıl_seçildi).
    """
    pos, neg = set(bio["total_pos"]), set(bio["total_neg"])
    kinds = []
    for span in spans:
        first = words_in_span(starts, ends, span, 0.0)[0]
        kind = "neutral"
        for j in context_words(first, boxes, bio["total_lookback"]):
            k = keyword_kind(words[j], pos, neg)
            if k:
                kind = k
                break
        kinds.append(kind)
    for want, how in (("pos", "keyword"), ("neutral", "fallback_neutral")):
        idx = [i for i, k in enumerate(kinds) if k == want]
        if idx:
            return spans[idx[-1]], how
    return spans[-1], "fallback_last"


def label_receipt(words, boxes, entities, threshold, bio):
    text = " ".join(w.upper() for w in words)
    starts, pos = [], 0
    for w in words:
        starts.append(pos)
        pos += len(w) + 1
    ends = [s + len(w) for s, w in zip(starts, words)]

    labels = ["O"] * len(words)
    info = {}
    for field in ORDER:
        value = norm(entities.get(FIELD_KEYS[field]))
        if not value:
            info[field] = {"status": "empty"}
            continue
        spans = exact_spans(text, value, field)
        status, score, cover, pick = "exact", 100.0, 0.0, None
        if spans:
            if field == "TOTAL" and len(spans) > 1:
                if bio["total_label"] == "keyword":
                    span, pick = pick_total(spans, words, boxes, starts, ends, bio)
                    spans = [span]
            elif field not in LABEL_ALL:
                spans = spans[:1]
        else:
            al = fuzz.partial_ratio_alignment(value, text)
            if al.score < threshold:
                info[field] = {"status": "unmatched", "value": value, "best_score": round(al.score, 1),
                               "best_text": text[al.dest_start:al.dest_end]}
                continue
            spans, status, score, cover = [(al.dest_start, al.dest_end)], "fuzzy", al.score, 0.5

        n_labeled, conflicts = 0, 0
        for span in spans:
            idx = words_in_span(starts, ends, span, cover)
            if not idx or any(labels[i] != "O" for i in idx):
                conflicts += 1
                continue
            labels[idx[0]] = f"B-{field}"
            for i in idx[1:]:
                labels[i] = f"I-{field}"
            n_labeled += 1

        if n_labeled == 0:
            info[field] = {"status": "unmatched", "value": value, "reason": "conflict"}
            continue
        info[field] = {"status": status, "value": value, "score": round(score, 1),
                       "occurrences": n_labeled, "conflicts": conflicts, "pick": pick,
                       "matched_text": " | ".join(text[a:b] for a, b in spans)}
    return labels, info


def load_raw(raw_dir, split):
    f = next(raw_dir.rglob(f"{split}-*.parquet"))
    for row in pq.read_table(f).to_pylist():
        rid = row["image"]["path"].rsplit(".", 1)[0]
        w, h = Image.open(io.BytesIO(row["image"]["bytes"])).size
        yield rid, w, h, row["objects"]


def iter_gt(paths):
    """Yer gerçeği OCR: satırlar kelimelere bölünür. Dönüş: (id, w, h, kelimeler, kutular, alanlar)."""
    for raw_split in ("train", "test"):
        for rid, w, h, obj in load_raw(paths["raw_dir"], raw_split):
            words, boxes = line_words(obj["text"], obj["bbox"])
            yield rid, w, h, words, boxes, obj["entities"]


def iter_tesseract(paths, split_names):
    """Tesseract önbelleği (run_ocr.py): kelime + kutu önbellekten, alan değerleri parquet'ten."""
    entities = {}
    for f in paths["raw_dir"].rglob("*.parquet"):
        t = pq.read_table(f, columns=["image", "objects"]).to_pylist()
        entities.update({r["image"]["path"].rsplit(".", 1)[0]: r["objects"]["entities"] for r in t})
    for split in split_names:
        for line in open(paths["ocr_dir"] / f"{split}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            yield r["id"], r["width"], r["height"], r["words"], r["boxes"], entities[r["id"]]


def main():
    cfg = load_config()
    if len(sys.argv) > 1:
        cfg["bio"]["total_label"] = sys.argv[1]
    source = sys.argv[2] if len(sys.argv) > 2 else "gt"
    assert cfg["bio"]["total_label"] in ("keyword", "all")
    assert source in ("gt", "tesseract")
    paths = cfg["paths"]
    threshold = cfg["bio"]["fuzzy_threshold"]
    splits = json.loads(paths["splits"].read_text(encoding="utf-8"))
    which = {rid: name for name in ("train", "val", "test") for rid in splits[name]}

    mode = cfg["bio"]["total_label"]
    name = mode if source == "gt" else f"{mode}_tesseract"
    # tesseract kaynağında test bilerek üretilmez (uçtan uca değerlendirme OCR önbelleğini kullanır)
    split_names = ("train", "val", "test") if source == "gt" else ("train", "val")
    receipts = iter_gt(paths) if source == "gt" else iter_tesseract(paths, split_names)
    out_dir = paths["processed_dir"] / name
    out_dir.mkdir(parents=True, exist_ok=True)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)
    outs = {s: open(out_dir / f"{s}.jsonl", "w", encoding="utf-8") for s in split_names}

    counts = {s: Counter() for s in outs}
    unmatched, fuzzy, multi, picks, fallbacks = [], [], Counter(), Counter(), []
    for rid, w, h, words, boxes, entities in receipts:
        split = which[rid]
        if split not in outs:
            continue
        labels, info = label_receipt(words, boxes, entities, threshold, cfg["bio"])
        outs[split].write(json.dumps({"id": rid, "width": w, "height": h, "words": words,
                                      "boxes": boxes, "labels": labels}, ensure_ascii=False) + "\n")
        counts[split]["receipts"] += 1
        if source == "tesseract":
            counts[split]["empty_ocr"] += not words
        bad = False
        for field, d in info.items():
            counts[split][f"{field}_{d['status']}"] += 1
            if d["status"] == "unmatched":
                unmatched.append({"split": split, "id": rid, "field": field, **d})
                bad = True
            elif d["status"] == "fuzzy":
                fuzzy.append({"split": split, "id": rid, "field": field, **d})
            if d.get("occurrences", 0) > 1:
                multi[field] += 1
            if d.get("pick"):
                picks[d["pick"]] += 1
                if d["pick"] != "keyword":
                    fallbacks.append({"split": split, "id": rid, "value": d["value"]})
        counts[split]["receipts_with_unmatched"] += bad
    for f in outs.values():
        f.close()

    report = {"fuzzy_threshold": threshold, "total_label": cfg["bio"]["total_label"],
              "counts": {k: dict(v) for k, v in counts.items()},
              "multi_occurrence_receipts": dict(multi), "total_pick": dict(picks),
              "total_fallbacks": fallbacks, "unmatched": unmatched, "fuzzy": fuzzy}
    if source != "gt":
        report["source"] = source
    (paths["reports_dir"] / f"bio_report_{name}.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    unmatched_txt = "bio_unmatched.txt" if source == "gt" else f"bio_unmatched_{name}.txt"
    with open(paths["reports_dir"] / unmatched_txt, "w", encoding="utf-8") as f:
        for u in unmatched:
            f.write(f"[{u['split']}] {u['id']} {u['field']}: '{u['value']}'"
                    f"  en_yakın({u.get('best_score', '-')}): '{u.get('best_text', u.get('reason', ''))}'\n")

    fields = cfg["labels"]
    print(f"{'split':6s} {'fiş':>4s}  " + "  ".join(f"{fl:>18s}" for fl in fields) + "   eşleşmeyen fiş")
    print(f"{'':6s} {'':>4s}  " + "  ".join(f"{'tam/bulanık/yok/boş':>18s}" for _ in fields))
    for s, c in counts.items():
        cells = [f"{c[f'{fl}_exact']}/{c[f'{fl}_fuzzy']}/{c[f'{fl}_unmatched']}/{c[f'{fl}_empty']}"
                 for fl in fields]
        print(f"{s:6s}{c['receipts']:>4d}  " + "  ".join(f"{x:>18s}" for x in cells)
              + f"   {c['receipts_with_unmatched']}")
    print(f"total_label={cfg['bio']['total_label']}  birden çok yerde etiketlenen fiş: {dict(multi)}")
    print(f"TOTAL seçimi (birden çok geçişli fişler): {dict(picks)}")
    print(f"toplam eşleşmeyen alan: {len(unmatched)}, bulanık eşleşme: {len(fuzzy)}")
    if source == "tesseract":
        print("OCR'ı boş dönen fiş: " + ", ".join(f"{s}={c['empty_ocr']}" for s, c in counts.items()))


if __name__ == "__main__":
    main()
