"""Kelime + kutu listesinden LayoutLM ile alan değerlerini çıkarır.

predict_word_probs(): fişi pencerelere böler, modeli çalıştırır, kelime başına etiket olasılığı döner.
decode_fields():      kelime etiketlerinden COMPANY / DATE / ADDRESS / TOTAL metnini oluşturur.
  - Ardışık B-X, I-X, I-X ... kelimeleri bir aralık (span) oluşturur.
  - COMPANY, DATE, TOTAL: ortalama olasılığı en yüksek aralık seçilir.
  - ADDRESS: adres birden çok satıra yayıldığı için tüm ADDRESS kelimeleri sırayla birleştirilir.
  - TOTAL: yalnızca tutar biçiminde (ör. 9.00) sayı içeren aralıklar aday olur. Böyle bir
    aralık yoksa, tutar biçimli kelimeler arasından TOTAL olasılığı en yüksek olan seçilir
    (yedek kural); fişte hiç tutar yoksa sayı içeren herhangi bir kelime.
clean_value(): kelime düzeyi etiketlemenin fazladan aldığı kısmı atar
  (ör. "DATE:25/12/2018" -> "25/12/2018", "RM9.00" -> "9.00", şirket adına yapışık
  "(728384-M)" sicil no). Biçim değiştirmez.
evaluate.py ve extract_fields() bu modülü kullanır.
"""
import re

import torch
from transformers import AutoTokenizer, LayoutLMForTokenClassification

from layout_data import FIELDS, LABEL2ID, LABELS, collate, encode_receipt, merge_window_preds

DATE_RE = re.compile(r"\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}"          # 2018-03-18 (yıl başta)
                     r"|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"        # 25/12/2018, 12-01-19
                     r"|\d{1,2}\s*[A-Z]{3}\s*\d{2,4}|\d{8}", re.I)  # 03 MAR 19, 20180304
REGNO_RE = re.compile(r"\s*\(\s*[A-Z0-9]*\d[A-Z0-9\-]*\s*\)\s*$", re.I)  # sondaki (728384-M)
AMOUNT_RE = re.compile(r"\d[\d,]*\.\d{1,2}|\d[\d,]*")
MONEY_RE = re.compile(r"\d[\d,]*[.,]\d{2}(?!\d)")                      # 9.00, 1,234.50, 12,50


def load_model(model_dir, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = LayoutLMForTokenClassification.from_pretrained(model_dir, use_kernels=False)
    return tok, model.to(device).eval()


@torch.no_grad()
def predict_word_probs(words, boxes, width, height, tok, model, max_len=512, stride=128):
    """(n_words, n_labels) olasılık tensörü (CPU) döner."""
    if not words:
        return torch.zeros(0, len(LABELS))
    wins = encode_receipt(words, boxes, width, height, tok, None, max_len, stride)
    batch = collate(wins, tok.pad_token_id)
    batch.pop("labels")
    dev = next(model.parameters()).device
    batch = {k: v.to(dev) for k, v in batch.items()}
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        logits = model(**batch).logits
    probs = logits.float().softmax(-1).cpu()
    return merge_window_preds(len(words), wins, [probs[k] for k in range(len(wins))])


def onehot_probs(labels):
    """Doğru etiketleri olasılık tensörüne çevirir (oracle/üst sınır ölçümü için)."""
    p = torch.zeros(len(labels), len(LABELS))
    p[torch.arange(len(labels)), [LABEL2ID[l] for l in labels]] = 1.0
    return p


def spans_of(pred_labels, probs, field):
    """field için (başlangıç, bitiş, ortalama_olasılık) aralıklarını döner."""
    b, i_ = LABEL2ID[f"B-{field}"], LABEL2ID[f"I-{field}"]
    spans, start = [], None
    for k, lab in enumerate(pred_labels + [-1]):
        cont = lab == i_ and start is not None
        if start is not None and not cont:
            sc = probs[start:k, [b, i_]].sum(-1).mean().item()
            spans.append((start, k, sc))
            start = None
        if lab == b or (lab == i_ and start is None):
            start = k
    return spans


def clean_value(field, text):
    if field == "DATE":
        m = DATE_RE.search(text)
        return m.group() if m else text
    if field == "TOTAL":
        m = AMOUNT_RE.search(text.replace(" ", ""))
        return m.group() if m else text
    if field == "COMPANY":
        return REGNO_RE.sub("", text)
    return text


MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def _valid(d, m, y):
    import datetime
    y = y + 2000 if y < 100 else y
    try:
        return datetime.date(y, m, d).strftime("%d.%m.%Y")
    except ValueError:
        return None


def normalize_date(text):
    """Fişteki tarihi GG.AA.YYYY biçimine çevirir; çözülemezse None.
    Malezya fişleri gün/ay sırasıyla yazar; ilk sayı 12'den büyük değilse ve ikincisi
    12'den büyükse ay/gün kabul edilir. İki haneli yıl 20YY sayılır."""
    t = (text or "").upper()
    m = re.search(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})", t)                     # 2018-03-18
    if m:
        return _valid(int(m[3]), int(m[2]), int(m[1]))
    m = re.search(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", t)                   # 25/12/2018
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        return _valid(a, b, y) or _valid(b, a, y)
    m = re.search(r"(\d{1,2})[\s/\-.]*([A-Z]{3})[A-Z]*[\s,./\-]*(\d{2,4})", t)    # 03 MAR 2019, 24-MAR-2018
    if m and m[2] in MONTHS:
        return _valid(int(m[1]), MONTHS[m[2]], int(m[3]))
    m = re.search(r"([A-Z]{3})[A-Z]*\s*(\d{1,2}),?\s*(\d{4})", t)                  # OCT 3, 2016
    if m and m[1] in MONTHS:
        return _valid(int(m[2]), MONTHS[m[1]], int(m[3]))
    m = re.search(r"(?<!\d)(\d{8})(?!\d)", t)                                       # 20180304 / 04032018
    if m:
        s = m[1]
        return _valid(int(s[6:]), int(s[4:6]), int(s[:4])) or _valid(int(s[:2]), int(s[2:4]), int(s[4:]))
    return None


def parse_total(text):
    """Toplamı ondalık sayıya çevirir (RM, $, binlik virgül atılır); çözülemezse None.
    Tek virgül ve ardından 2 hane varsa ondalık virgül sayılır (12,50 -> 12.5)."""
    t = re.sub(r"\s+", "", (text or "").upper()).replace("RM", "").replace("$", "")
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", t)
    if not m:
        return None
    s = m.group()
    if "." not in s and re.fullmatch(r"-?\d+,\d{2}", s):
        s = s.replace(",", ".")
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def decode_fields(words, probs):
    """Dönüş: {"company": (metin, skor), "date": ..., "address": ..., "total": ...}"""
    out = {f.lower(): ("", 0.0) for f in FIELDS}
    if not words:
        return out
    pred = probs.argmax(-1).tolist()
    for field in FIELDS:
        spans = spans_of(pred, probs, field)
        if field == "ADDRESS" and spans:
            idx = [k for s, e, _ in spans for k in range(s, e)]
            text = " ".join(words[k] for k in idx)
            score = sum(sc * (e - s) for s, e, sc in spans) / len(idx)
        elif field == "TOTAL":
            # yalnızca tutar biçiminde sayı içeren aralıklar ("RM" ya da ".80" tek başına sayılmaz)
            money = [x for x in spans if MONEY_RE.search(" ".join(words[x[0]:x[1]]))]
            if money:
                s, e, score = max(money, key=lambda x: x[2])
                text = " ".join(words[s:e])
            else:  # yedek kural: tutar biçimli kelimeler, yoksa sayı içeren herhangi bir kelime
                cand = [k for k, w in enumerate(words) if MONEY_RE.search(w)] or \
                       [k for k, w in enumerate(words) if re.search(r"\d", w)]
                if not cand:
                    continue
                col = [LABEL2ID["B-TOTAL"], LABEL2ID["I-TOTAL"]]
                k = max(cand, key=lambda k: probs[k, col].sum().item())
                text, score = words[k], probs[k, col].sum().item()
        elif spans:
            s, e, score = max(spans, key=lambda x: x[2])
            text = " ".join(words[s:e])
        else:
            continue
        out[field.lower()] = (clean_value(field, text), score)
    return out
