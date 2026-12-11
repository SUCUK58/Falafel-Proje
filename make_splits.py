"""SROIE eğitim kısmını (626) sabit seed ile 526 eğitim / 100 doğrulama olarak böler.

Test kısmı (347) olduğu gibi kalır. Fişler dosya adıyla (ör. X00016469612) tutulur.
Sonuç config.yaml'daki paths.splits dosyasına (splits.json) yazılır.
Kullanım: python make_splits.py
"""
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from common import load_config


def receipt_ids(raw_dir, split):
    f = next(raw_dir.rglob(f"{split}-*.parquet"))
    paths = pq.read_table(f, columns=["image"]).column("image").to_pylist()
    return sorted(Path(p["path"]).stem for p in paths)


def main():
    cfg = load_config()
    raw_dir = cfg["paths"]["raw_dir"]

    train_all = receipt_ids(raw_dir, "train")
    test = receipt_ids(raw_dir, "test")
    assert len(train_all) == 626 and len(test) == 347, (len(train_all), len(test))
    assert not set(train_all) & set(test), "eğitim ve test kesişiyor"

    shuffled = train_all[:]
    random.Random(cfg["seed"]).shuffle(shuffled)
    n_val = cfg["data"]["n_val"]
    splits = {
        "seed": cfg["seed"],
        "source": (raw_dir / "SOURCE.txt").read_text(encoding="utf-8").strip(),
        "train": sorted(shuffled[n_val:]),
        "val": sorted(shuffled[:n_val]),
        "test": test,
    }

    out = cfg["paths"]["splits"]
    out.write_text(json.dumps(splits, indent=1), encoding="utf-8")
    print(f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} -> {out}")


if __name__ == "__main__":
    main()
