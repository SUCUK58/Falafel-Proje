"""Bir bölmenin fiş görüntülerini parquet'teki ham baytlarıyla (yeniden sıkıştırmadan) klasöre yazar.

A0 (temiz) koşulunun görüntü klasörü ve bozulma üretecinin girdisi budur; dosya adları <fiş id>.jpg
olduğundan eval_ablation.py doğrudan kullanabilir.
Kullanım:
  python dump_images.py --split val --out ablation/A0_val
  python dump_images.py --split test --out ablation/A0_test --allow-test   # yalnızca onaydan sonra
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from common import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--out", required=True, help="çıktı klasörü")
    ap.add_argument("--allow-test", action="store_true", help="test kümesine dokunmak için açık onay")
    args = ap.parse_args()
    assert args.split != "test" or args.allow_test, "test kümesi yalnızca --allow-test ile (onay gerekir)"

    cfg = load_config()
    ids = set(json.loads(cfg["paths"]["splits"].read_text(encoding="utf-8"))[args.split])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for pf in sorted(cfg["paths"]["raw_dir"].rglob("*.parquet")):
        for row in pq.read_table(pf, columns=["image"]).to_pylist():
            rid, ext = row["image"]["path"].rsplit(".", 1)
            if rid in ids:
                (out / f"{rid}.{ext.lower()}").write_bytes(row["image"]["bytes"])
                n += 1
    print(f"{n} görüntü ({args.split}) -> {out}")


if __name__ == "__main__":
    main()
