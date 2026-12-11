"""Uçtan uca anahtar bilgi çıkarımı: fiş görüntüsü -> {"company", "date", "address", "total"}.

extract_fields(image_path)
  1. Görüntü Tesseract ile okunur (kelime + kutu + güven); dil config extract.lang (eng ya da
     tur+eng), dil dosyaları paths.tessdata_dir. Güveni extract.min_conf altındaki kelimeler atılır.
  2. Eğitilmiş LayoutLM (config extract.model_dir) kelimeleri etiketler, fields.decode_fields
     alan metinlerini çıkarır.
  3. Tarih GG.AA.YYYY metnine, toplam float'a çevrilir.
  Bulunamayan ya da çözülemeyen alan None döner. Model ilk çağrıda bir kez yüklenir.

Takım arkadaşının Gradio arayüzü bu fonksiyonu çağırır; imza değişmemeli.
Komut satırından deneme: python extract.py fis.jpg
"""
import sys

import pytesseract
from PIL import Image, ImageOps

from common import ROOT, load_config
from fields import decode_fields, load_model, normalize_date, parse_total, predict_word_probs
from run_ocr import ocr_words

_STATE = {}


def _setup():
    if not _STATE:
        cfg = load_config()
        pytesseract.pytesseract.tesseract_cmd = cfg["tesseract_cmd"]
        model_dir = ROOT / cfg["extract"]["model_dir"]
        _STATE["tok"], _STATE["model"] = load_model(model_dir)
        _STATE["cfg"] = cfg
    return _STATE


def fields_from_ocr(ocr, tok, model, cfg, min_conf=None):
    """OCR sonucundan (run_ocr.ocr_words biçimi + width/height) alanları çıkarır.
    Dönüş: (normalize edilmiş sözlük, ham metin sözlüğü). evaluate.py de bunu kullanır."""
    min_conf = cfg["extract"]["min_conf"] if min_conf is None else min_conf
    keep = [i for i, c in enumerate(ocr["conf"]) if c >= min_conf]
    words = [ocr["words"][i] for i in keep]
    boxes = [ocr["boxes"][i] for i in keep]
    probs = predict_word_probs(words, boxes, ocr["width"], ocr["height"], tok, model,
                               cfg["train"]["max_len"], cfg["train"]["stride"])
    raw = {k: v[0] for k, v in decode_fields(words, probs).items()}
    out = {"company": raw["company"] or None,
           "date": normalize_date(raw["date"]),
           "address": raw["address"] or None,
           "total": parse_total(raw["total"])}
    return out, raw


def extract_fields(image_path):
    """Fiş görüntüsünden {"company", "date", "address", "total"} çıkarır.
    date: "GG.AA.YYYY" (str) ya da None; total: float ya da None; diğerleri str ya da None."""
    st = _setup()
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    cfg = st["cfg"]
    ocr = {"width": img.width, "height": img.height,
           **ocr_words(img, cfg["extract"].get("lang", "eng"), cfg["paths"].get("tessdata_dir"))}
    out, _ = fields_from_ocr(ocr, st["tok"], st["model"], st["cfg"])
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, extract_fields(p))
