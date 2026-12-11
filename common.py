"""Ortak yardımcılar: config.yaml'ı okur ve göreli yolları proje köküne göre çözer.

Ayrıca transformers'ın Hugging Face Hub'dan çalıştırılabilir "kernel" kodu indirmesini
kapatır (USE_HUB_KERNELS=NO); modeller yalnızca standart PyTorch katmanlarıyla çalışır.
"""
import os
from pathlib import Path

import yaml

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

ROOT = Path(__file__).resolve().parent


def load_config(path=ROOT / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (ROOT / v).resolve() for k, v in cfg["paths"].items()}
    return cfg
