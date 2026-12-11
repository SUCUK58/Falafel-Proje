"""LayoutLM-BASE (microsoft/layoutlm-base-uncased) ile SROIE BIO token sınıflandırma eğitimi.

Girdi : data/processed/<labels>/{train,val}.jsonl  (build_bio.py çıktısı)
Çıktı : models/<run>/best  (doğrulama F1'i en iyi model + tokenizer)
        models/<run>/train_summary.json
        (ara checkpoint'ler eğitim bitince silinir)
Doğrulama metriği seqeval varlık F1'idir (kelimenin ilk alt-token'ı üzerinden);
erken durdurma buna göre yapılır. Alan bazlı exact-match F1 evaluate.py'de hesaplanır.

Kullanım:
  python train.py --labels keyword                  # tam eğitim
  python train.py --labels keyword --limit 20 --epochs 25 --patience 25 --run smoke   # deneme koşusu
"""
import argparse
import json
import shutil

import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, EarlyStoppingCallback, LayoutLMForTokenClassification,
                          Trainer, TrainingArguments, set_seed)

from common import load_config
from layout_data import LABEL2ID, LABELS, collate, encode_receipt


class WindowDataset(Dataset):
    def __init__(self, path, tokenizer, tcfg, limit=None):
        self.items, self.n_receipts, self.n_empty = [], 0, 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if limit and self.n_receipts >= limit:
                    break
                r = json.loads(line)
                if not r["words"]:  # Tesseract hiçbir kelime okuyamadıysa öğrenilecek bir şey yok
                    self.n_empty += 1
                    continue
                self.items += encode_receipt(r["words"], r["boxes"], r["width"], r["height"], tokenizer,
                                             r["labels"], tcfg["max_len"], tcfg["stride"])
                self.n_receipts += 1

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=-1)
    y_true, y_pred = [], []
    for pr, la in zip(preds, p.label_ids):
        keep = la != -100
        y_true.append([LABELS[i] for i in la[keep]])
        y_pred.append([LABELS[i] for i in pr[keep]])
    print(classification_report(y_true, y_pred, digits=4))
    return {"precision": precision_score(y_true, y_pred), "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=None, help="keyword | all (varsayılan: config bio.total_label)")
    ap.add_argument("--run", default=None, help="çıktı klasör adı (varsayılan: layoutlm_<labels>)")
    ap.add_argument("--limit", type=int, default=None, help="ilk N fiş (deneme koşusu için)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None, help="erken durdurma sabrı (varsayılan: config)")
    args = ap.parse_args()

    cfg = load_config()
    tcfg = cfg["train"]
    labels_mode = args.labels or cfg["bio"]["total_label"]
    run = args.run or f"layoutlm_{labels_mode}"
    out_dir = cfg["paths"]["models_dir"] / run
    data_dir = cfg["paths"]["processed_dir"] / labels_mode
    set_seed(cfg["seed"])

    tok = AutoTokenizer.from_pretrained(tcfg["model_name"])
    train_ds = WindowDataset(data_dir / "train.jsonl", tok, tcfg, args.limit)
    val_ds = WindowDataset(data_dir / "val.jsonl", tok, tcfg, args.limit)
    print(f"train: {train_ds.n_receipts} fiş -> {len(train_ds)} pencere | "
          f"val: {val_ds.n_receipts} fiş -> {len(val_ds)} pencere | "
          f"boş OCR nedeniyle atlanan: train {train_ds.n_empty}, val {val_ds.n_empty}")

    model = LayoutLMForTokenClassification.from_pretrained(
        tcfg["model_name"], num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL2ID,
        use_kernels=False)  # Hub'dan doğrulanmamış kernel kodu indirilmesin

    targs = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=tcfg["batch_size"],
        per_device_eval_batch_size=tcfg["batch_size"] * 2,
        gradient_accumulation_steps=tcfg["grad_accum"],
        learning_rate=float(tcfg["lr"]),
        num_train_epochs=args.epochs or tcfg["epochs"],
        warmup_steps=float(tcfg["warmup_ratio"]),  # transformers 5: <1 ondalık = oran
        weight_decay=tcfg["weight_decay"],
        fp16=tcfg["fp16"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        train_sampling_strategy="group_by_length",  # benzer uzunluklar aynı batch'te: daha az dolgu
        dataloader_num_workers=0,
        report_to="none",
        seed=cfg["seed"],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=lambda b: collate(b, tok.pad_token_id),
                      compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(
                          early_stopping_patience=args.patience or tcfg["patience"])])
    trainer.train()

    best = trainer.evaluate()
    trainer.save_model(str(out_dir / "best"))
    tok.save_pretrained(str(out_dir / "best"))
    history = [h for h in trainer.state.log_history if "eval_f1" in h]
    summary = {"run": run, "labels": labels_mode, "limit": args.limit,
               "best_checkpoint": trainer.state.best_model_checkpoint,
               "best_val": {k: v for k, v in best.items() if k.startswith("eval_")},
               "epochs_run": trainer.state.epoch,
               "val_history": [{"epoch": h["epoch"], "f1": h["eval_f1"], "loss": h["eval_loss"]}
                               for h in history]}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)  # yer kazanmak için; en iyi model best/ altında
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
