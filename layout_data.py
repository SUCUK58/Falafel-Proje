"""LayoutLM girdisi hazırlama: etiket listesi, kutu normalizasyonu, kayan pencere.

encode_receipt() bir fişin kelimelerini ve piksel kutularını LayoutLM penceresine çevirir:
  - kutular 0-1000 aralığına normalize edilir,
  - etiket yalnızca kelimenin ilk alt-token'ına verilir, diğerlerine -100,
  - fiş 512 token'ı aşarsa kelime sınırından bölünen, 'stride' kadar örtüşen pencereler üretilir.
merge_window_preds() pencere tahminlerini kelime başına tek tahmine indirir
(her kelime, en çok bağlam gördüğü pencereden alınır). Eğitim ve extract_fields aynı kodu kullanır.
"""
import torch

FIELDS = ["COMPANY", "DATE", "ADDRESS", "TOTAL"]
LABELS = ["O"] + [f"{p}-{f}" for f in FIELDS for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
CLS_BOX, SEP_BOX, PAD_BOX = [0, 0, 0, 0], [1000, 1000, 1000, 1000], [0, 0, 0, 0]


def normalize_box(box, width, height):
    x0, y0, x1, y1 = box
    f = lambda v, s: max(0, min(1000, int(1000 * v / s)))
    return [f(x0, width), f(y0, height), f(x1, width), f(y1, height)]


def word_windows(n_tokens, budget, stride):
    """Kelime başına alt-token sayılarından [başlangıç, bitiş) kelime aralıkları üretir."""
    n, windows, s = len(n_tokens), [], 0
    while True:
        e, used = s, 0
        while e < n and used + n_tokens[e] <= budget:
            used += n_tokens[e]
            e += 1
        assert e > s, "tek bir kelime pencereye sığmıyor"
        windows.append((s, e))
        if e == n:
            return windows
        # sonraki pencere, bu pencerenin son ~stride token'ını tekrar görecek şekilde başlar
        s2, back = e, 0
        while s2 > s + 1 and back + n_tokens[s2 - 1] <= stride:
            s2 -= 1
            back += n_tokens[s2]
        s = s2


def encode_receipt(words, boxes, width, height, tokenizer, labels=None, max_len=512, stride=128):
    sub = [tokenizer.tokenize(w) or [tokenizer.unk_token] for w in words]
    nboxes = [normalize_box(b, width, height) for b in boxes]
    out = []
    for s, e in word_windows([len(t) for t in sub], max_len - 2, stride):
        ids, bbox, lab, word_ids = [tokenizer.cls_token_id], [CLS_BOX], [-100], [None]
        for i in range(s, e):
            tid = tokenizer.convert_tokens_to_ids(sub[i])
            ids += tid
            bbox += [nboxes[i]] * len(tid)
            word_ids += [i] * len(tid)
            first = LABEL2ID[labels[i]] if labels is not None else -100
            lab += [first] + [-100] * (len(tid) - 1)
        ids.append(tokenizer.sep_token_id)
        bbox.append(SEP_BOX)
        lab.append(-100)
        word_ids.append(None)
        assert len(ids) <= max_len, len(ids)
        out.append({"input_ids": ids, "bbox": bbox, "attention_mask": [1] * len(ids),
                    "labels": lab, "word_ids": word_ids, "span": (s, e)})
    return out


def collate(batch, pad_id=0):
    """Batch'i en uzun örneğe göre doldurur; model girdisi olmayan alanları atar."""
    L = max(len(x["input_ids"]) for x in batch)
    pad = lambda key, v: torch.tensor([x[key] + [v] * (L - len(x[key])) for x in batch])
    return {"input_ids": pad("input_ids", pad_id), "bbox": pad("bbox", PAD_BOX),
            "attention_mask": pad("attention_mask", 0), "labels": pad("labels", -100)}


def merge_window_preds(n_words, windows, window_scores):
    """window_scores[k]: k. pencerenin token başına skor tensörü (L, n_labels).
    Her kelime, ilk alt-token'ının skoruyla ve en çok bağlam gördüğü pencereden alınır.
    Dönüş: (n_words, n_labels) skor tensörü."""
    best = [(-1, None)] * n_words
    for win, scores in zip(windows, window_scores):
        s, e = win["span"]
        seen = set()
        for t, i in enumerate(win["word_ids"]):
            if i is None or i in seen:
                continue
            seen.add(i)
            margin = min(i - s, e - 1 - i)
            if margin > best[i][0]:
                best[i] = (margin, scores[t])
    return torch.stack([sc for _, sc in best])
