"""SROIE veri setini (626 eğitim / 347 test) Hugging Face'ten indirir.

Parquet dosyaları config.yaml'daki paths.raw_dir altına kaydedilir.
İndirilen commit kimliği raw_dir/SOURCE.txt'ye yazılır (tekrarlanabilirlik için).
Kullanım: python download_data.py
"""
from huggingface_hub import HfApi, snapshot_download

from common import load_config


def main():
    cfg = load_config()
    raw_dir = cfg["paths"]["raw_dir"]
    repo, rev = cfg["data"]["hf_repo"], cfg["data"]["hf_revision"]

    sha = HfApi().dataset_info(repo, revision=rev).sha
    snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=raw_dir)
    (raw_dir / "SOURCE.txt").write_text(f"{repo}@{sha}\n", encoding="utf-8")

    for p in sorted(raw_dir.rglob("*.parquet")):
        print(f"{p.relative_to(raw_dir)}  {p.stat().st_size / 2**20:.1f} MB")
    print(f"kaynak: {repo}@{sha}")


if __name__ == "__main__":
    main()
