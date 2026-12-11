"""Bir bölmedeki fiş görüntülerini Tesseract ile okur ve sonucu önbelleğe yazar.

Her fiş için kelime, piksel kutusu [x0, y0, x1, y1], güven (0-100) ve satır anahtarı
(blok, paragraf, satır) saklanır. CER analizi ve extract_fields'ın uçtan uca
değerlendirmesi Tesseract'ı yeniden çalıştırmadan bu dosyayı kullanır.
Çıktı: data/ocr/<split>.jsonl
Kullanım: python run_ocr.py --split test
"""
import argparse
import io
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq
import pytesseract
from PIL import Image

from common import load_config


def ocr_words(img, lang="eng", tessdata_dir=None):
    """pytesseract.image_to_data -> boş olmayan kelimeler (Tesseract'ın okuma sırasıyla).
    tessdata_dir verilirse dil dosyaları oradan okunur (ör. proje içindeki tessdata/ ile tur)."""
    # --tessdata-dir yerine ortam değişkeni: Windows'ta tırnak/boşluklu yol (Colab "My Drive") sorunu olmaz
    old = os.environ.get("TESSDATA_PREFIX")
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = str(Path(tessdata_dir))
    try:
        d = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
    finally:
        if tessdata_dir:
            if old is None:
                os.environ.pop("TESSDATA_PREFIX", None)
            else:
                os.environ["TESSDATA_PREFIX"] = old
    out = {"words": [], "boxes": [], "conf": [], "line": []}
    for i, w in enumerate(d["text"]):
        w = (w or "").strip()
        if not w or float(d["conf"][i]) < 0:
            continue
        x, y, bw, bh = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        out["words"].append(w)
        out["boxes"].append([x, y, x + bw, y + bh])
        out["conf"].append(round(float(d["conf"][i]), 1))
        out["line"].append([d["block_num"][i], d["par_num"][i], d["line_num"][i]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()

    cfg = load_config()
    paths = cfg["paths"]
    pytesseract.pytesseract.tesseract_cmd = cfg["tesseract_cmd"]
    ids = set(json.loads(paths["splits"].read_text(encoding="utf-8"))[args.split])

    paths["ocr_dir"].mkdir(parents=True, exist_ok=True)
    out = paths["ocr_dir"] / f"{args.split}.jsonl"
    t0, n = time.time(), 0
    with open(out, "w", encoding="utf-8") as f:
        for pf in sorted(paths["raw_dir"].rglob("*.parquet")):
            for row in pq.read_table(pf).to_pylist():
                rid = row["image"]["path"].rsplit(".", 1)[0]
                if rid not in ids:
                    continue
                img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                rec = {"id": rid, "width": img.width, "height": img.height, **ocr_words(img)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                if n % 50 == 0:
                    print(f"  {n}/{len(ids)} ({time.time() - t0:.0f} sn)")
    print(f"{n} fiş -> {out} ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
