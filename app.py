"""RestoLayout prototipi (Gradio): fiş görüntüsü -> [onarım] -> Tesseract -> LayoutLM -> alanlar.

Akış extract_fields ile aynıdır (aynı model, aynı ayarlar, aynı tarih/toplam çevirisi); arayüz
ek olarak modelin işaretlediği kelimeleri görüntü üzerinde, OCR metnini ve adım sürelerini gösterir.
Onarım seçenekleri restore.py'den gelir (docres_restore.py eklenince otomatik görünür).

Çalıştırma:  python app.py      -> tarayıcıda http://127.0.0.1:7860
"""
import time
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageOps

import restore
from extract import _setup
from fields import decode_fields, normalize_date, parse_total, predict_word_probs
from layout_data import LABELS
from run_ocr import ocr_words

COLORS = {"COMPANY": (230, 25, 75), "DATE": (60, 120, 216), "ADDRESS": (60, 170, 75), "TOTAL": (245, 130, 48)}
TR = {"company": "Firma", "date": "Tarih", "address": "Adres", "total": "Toplam"}
LANGS = {"İngilizce (eng)": "eng", "Türkçe + İngilizce (tur+eng)": "tur+eng"}
EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.*")
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
RESTORERS, RESTORE_NOTE = restore.load_restorers()


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def draw_fields(img, boxes, labels):
    """Modelin bir alana atadığı kelimeleri renkli kutuyla gösterir."""
    out = img.copy()
    d = ImageDraw.Draw(out, "RGBA")
    w = max(2, img.width // 400)
    for (x0, y0, x1, y1), lab in zip(boxes, labels):
        if lab == "O":
            continue
        c = COLORS[lab[2:]]
        d.rectangle([x0, y0, x1, y1], outline=c + (255,), fill=c + (50,), width=w)
    return out


def run(image, restorer_name, lang_name):
    if image is None:
        raise gr.Error("Önce bir fiş görüntüsü yükleyin.")
    st = _setup()
    cfg = st["cfg"]
    img = ImageOps.exif_transpose(image).convert("RGB")
    times = {}

    t = time.perf_counter()
    try:
        fixed, info = restore.apply(RESTORERS[restorer_name], img)
    except Exception as e:
        raise gr.Error(f"Onarım hatası: {e}")
    _sync()
    times["Onarım"] = time.perf_counter() - t

    t = time.perf_counter()
    ocr = ocr_words(fixed, LANGS[lang_name], cfg["paths"].get("tessdata_dir"))
    times["OCR (Tesseract)"] = time.perf_counter() - t

    # extract.fields_from_ocr ile aynı adımlar; kelime olasılıkları çizim için burada tutulur
    t = time.perf_counter()
    keep = [i for i, c in enumerate(ocr["conf"]) if c >= cfg["extract"]["min_conf"]]
    words = [ocr["words"][i] for i in keep]
    boxes = [ocr["boxes"][i] for i in keep]
    probs = predict_word_probs(words, boxes, fixed.width, fixed.height, st["tok"], st["model"],
                               cfg["train"]["max_len"], cfg["train"]["stride"])
    dec = decode_fields(words, probs)
    raw = {k: v[0] for k, v in dec.items()}
    out = {"company": raw["company"] or None, "date": normalize_date(raw["date"]),
           "address": raw["address"] or None, "total": parse_total(raw["total"])}
    _sync()
    times["LayoutLM + çözümleme"] = time.perf_counter() - t

    labels = [LABELS[i] for i in probs.argmax(-1).tolist()] if words else []
    marked = draw_fields(fixed, boxes, labels)

    rows = [[TR[k], "—" if out[k] is None else str(out[k]), raw[k] or "—",
             f"{dec[k][1]:.2f}" if raw[k] else "—"] for k in out]
    total = sum(times.values())
    timing = " | ".join(f"{k}: {v:.2f} sn" for k, v in times.items() if k != "Onarım" or RESTORERS[restorer_name])
    status = f"**Toplam süre: {total:.2f} sn** ({timing}) — {len(words)} kelime okundu"
    if info:
        status += "\n\nOnarım bilgisi: " + ", ".join(f"{k}: {v}" for k, v in info.items())
    if not words:
        status += "\n\n⚠️ Tesseract görüntüde metin bulamadı."
    ocr_text = " ".join(ocr["words"])
    return fixed, marked, rows, out, status, ocr_text


LEGEND = " ".join(f"<span style='background:rgb{c};color:white;padding:2px 8px;border-radius:4px'>{TR[f.lower()]}</span>"
                  for f, c in COLORS.items())

with gr.Blocks(title="RestoLayout — Fiş Bilgi Çıkarımı") as demo:
    gr.Markdown("# RestoLayout — Fiş Bilgi Çıkarımı\n"
                "Fiş görüntüsü → (onarım) → Tesseract OCR → LayoutLM → firma, tarih, adres, toplam")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Fiş görüntüsü", sources=["upload", "clipboard", "webcam"])
            restorer = gr.Dropdown(list(RESTORERS), value=restore.NONE, label="Onarım")
            lang = gr.Radio(list(LANGS), value=next(k for k, v in LANGS.items() if v == "eng"),
                            label="OCR dili", info="Model İngilizce (SROIE) fişlerle eğitildi")
            btn = gr.Button("Bilgileri çıkar", variant="primary")
            gr.Markdown(f"<small>{RESTORE_NOTE}</small>")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=inp, label="Örnek fişler (SROIE doğrulama kümesi)")
        with gr.Column(scale=2):
            status = gr.Markdown()
            table = gr.Dataframe(headers=["Alan", "Sonuç", "Okunan metin", "Güven"],
                                 label="Çıkarılan bilgiler", interactive=False, wrap=True)
            with gr.Row():
                fixed_img = gr.Image(label="Modelin gördüğü görüntü (onarım sonrası)", interactive=False)
                marked_img = gr.Image(label="Modelin işaretlediği kelimeler", interactive=False)
            gr.Markdown(LEGEND)
            with gr.Accordion("extract_fields çıktısı (JSON)", open=False):
                js = gr.JSON()
            with gr.Accordion("Tesseract'ın okuduğu metin", open=False):
                ocr_box = gr.Textbox(lines=8, show_label=False)
    btn.click(run, [inp, restorer, lang], [fixed_img, marked_img, table, js, status, ocr_box])

if __name__ == "__main__":
    _setup()  # model ilk istekte değil, açılışta yüklensin
    demo.launch(server_name="127.0.0.1", server_port=7860)
