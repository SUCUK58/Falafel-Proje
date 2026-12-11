# RestoLayout — Düşük kaliteli fiş görüntülerinde bozulmaya duyarlı restorasyon ve anahtar bilgi çıkarımı

**Takım:** Falafel · Görüntü İşleme dersi projesi

Fiş fotoğrafından **firma, tarih, adres ve toplam** bilgisini çıkaran uçtan uca sistem:

```
fiş görüntüsü → bozulma sınıflandırıcısı → DocRes restorasyonu → Tesseract OCR → LayoutLM → {firma, tarih, adres, toplam}
```

Bu depodaki bölümler ve sorumluları:

| Bölüm | Dosyalar | Sorumlu |
|---|---|---|
| LayoutLM-BASE'in SROIE üzerinde yeniden üretimi, Tesseract OCR, anahtar bilgi çıkarımı, A0–A4 değerlendirmesi, prototip arayüzü | bu README'de anlatılan betikler | Sefa BALLI |
| Bozulma üreteci (A1 görüntüleri) | _eklenecek_ | Hayati |
| Bozulma sınıflandırıcısı + DocRes restorasyonu (A2–A4) | `docres_restore.py` (_eklenecek_) | Yusuf |

---

## Sonuçlar

Bütün sayılar SROIE test kümesinde (347 fiş), alan bazlı exact-match F1 (büyük harf, boşluklar yok sayılır; toplamda RM/$ ve binlik virgül atılır).

**Hedef 1: LayoutLM-BASE yeniden üretimi** (makaledeki kurulum: yer gerçeği OCR metni ve kutuları)

| | Firma | Tarih | Adres | Toplam | **Genel** |
|---|---|---|---|---|---|
| Bizim sonuç | 0.9420 | 0.9855 | 0.8329 | 0.9610 | **0.9303** |
| Hedef / makale | | | | | 0.9238 / 0.9438 |

Doğru etiketlerle üst sınır (oracle): 0.9521. Tesseract OCR karakter hata oranı (CER, test): 0.263.

**Uçtan uca: görüntü → Tesseract → LayoutLM** (prototipte kullanılan model; öneri Risk 4 B planı: LayoutLM Tesseract çıktısıyla yeniden eğitildi)

| | Firma | Tarih | Adres | Toplam | **Genel** |
|---|---|---|---|---|---|
| Test | 0.5388 | 0.7773 | 0.4160 | 0.6382 | **0.5902** |

Uçtan uca düşüşün ana nedeni OCR hatalarıdır: doğrulama kümesinde doğru değerin Tesseract metninde aynen geçtiği fişlerin oranı firmada 0.51, tarihte 0.64, adreste 0.38, toplamda 0.77; model bu tavana yakın çalışır. Görüntü başına süre ~1 sn (GTX 1650 Ti).

Sonuç dosyaları `results/` klasöründedir (fiş bazında tahminler ve hatalar dahil). Eğitim günlükleri `models/*/train_log.txt` ve `models/*/train_summary.json`.

---

## Kurulum

Windows 11 + Python 3.12 + NVIDIA GTX 1650 Ti (4 GB) üzerinde denendi. GPU zorunlu değildir; CPU'da da çalışır, yalnızca eğitim çok yavaşlar.

1. **Tesseract 5** kurun ([UB Mannheim Windows sürümü](https://github.com/UB-Mannheim/tesseract/wiki); Linux/Colab: `apt install tesseract-ocr`). Kurulum yolu farklıysa `config.yaml` içindeki `tesseract_cmd` satırını değiştirin. Dil dosyaları (eng, osd, tur) depodaki `tessdata/` klasöründedir.
2. **Sanal ortam ve paketler:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cu126   # CPU için: pip install torch
   pip install -r requirements.txt
   ```
3. **Veri:** SROIE ([rth/sroie-2019-v2](https://huggingface.co/datasets/rth/sroie-2019-v2), sabit commit) indirilir ve sabit seed ile bölünür. `splits.json` depoda olduğundan ikinci komut isteğe bağlıdır, aynı bölmeyi üretir.
   ```bash
   python download_data.py         # ~480 MB -> data/raw
   python make_splits.py           # 526 eğitim / 100 doğrulama / 347 test (seed 42)
   ```
4. **Model ağırlıkları:** Her model ~400 MB olduğundan depoda değil, [Releases](https://github.com/SUCUK58/Falafel-Proje/releases/tag/v1.0) bölümündedir:
   - [`layoutlm_keyword_tesseract.zip`](https://github.com/SUCUK58/Falafel-Proje/releases/download/v1.0/layoutlm_keyword_tesseract.zip): prototip ve `extract_fields` (uçtan uca, test F1 0.5902)
   - [`layoutlm_keyword.zip`](https://github.com/SUCUK58/Falafel-Proje/releases/download/v1.0/layoutlm_keyword.zip): Hedef 1 yeniden üretimi (yer gerçeği OCR, test F1 0.9303)

   Zip'leri `models/` klasörünün içine açın; `models/layoutlm_keyword_tesseract/best/` ve `models/layoutlm_keyword/best/` oluşur. Ya da aşağıdaki komutlarla modelleri yeniden eğitin.

Bütün yollar ve hiperparametreler `config.yaml`'dadır; Colab/Kaggle'a taşırken genellikle yalnızca `paths` ve `tesseract_cmd` değişir.

---

## Prototip

```bash
python app.py                   # tarayıcıda http://127.0.0.1:7860
```

Fiş yükleyin (dosya, pano ya da kamera), onarım ve OCR dilini seçip **Bilgileri çıkar**'a basın. Ekranda çıkarılan alanlar, modelin işaretlediği kelimeler (renkli), adım süreleri ve Tesseract metni görünür. Onarım seçenekleri `docres_restore.py` proje köküne konunca otomatik eklenir (biçim: `restore.py` başındaki açıklama).

Kod içinden kullanım:

```python
from extract import extract_fields
extract_fields("fis.jpg")
# {'company': 'ABC HO TRADING', 'date': '09.01.2019', 'address': 'No,2&4, JALAN HARMONT 3/2, ...', 'total': 31.0}
```

Tarih `GG.AA.YYYY` metni, toplam `float` döner; bulunamayan alan `None`. Komut satırından: `python extract.py fis1.jpg fis2.jpg`.

Türkçe fişler için `config.yaml`'da `extract.lang: tur+eng` yapılabilir (arayüzde de seçilebilir). Model İngilizce (Malezya) fişlerle eğitildiğinden Türkçe fişlerde başarım düşüktür.

---

## Sonuçları yeniden üretme

```bash
# 1) Yer gerçeği OCR ile BIO etiketleri ve eğitim (Hedef 1)
python build_bio.py keyword gt
python train.py --labels keyword                       # -> models/layoutlm_keyword
python evaluate.py --model keyword --split val
python evaluate.py --model keyword --split test --cer  # test: 0.9303

# 2) Tesseract çıktısıyla eğitim (uçtan uca model, prototip)
python run_ocr.py --split train ; python run_ocr.py --split val ; python run_ocr.py --split test
python build_bio.py keyword tesseract
python train.py --labels keyword_tesseract --run layoutlm_keyword_tesseract
python evaluate.py --model models/layoutlm_keyword_tesseract/best --split test --ocr tesseract --min-conf 0
```

Eğitim: en fazla 30 epoch, doğrulama F1'i 3 epoch iyileşmezse erken durdurma, etkin batch 16, lr 5e-5, fp16, 512 token kayan pencere (adım 128). GTX 1650 Ti'de bir eğitim ~30–50 dk (9–14 epoch), eğitim kümesinin Tesseract ile okunması ~9 dk sürer.

| Dosya | Görev |
|---|---|
| `download_data.py`, `make_splits.py` | Veriyi indirir, sabit bölmeyi üretir |
| `run_ocr.py` | Görüntüleri Tesseract ile okur (kelime, kutu, güven) |
| `build_bio.py` | Alan değerlerini kelimelerle eşleştirip BIO etiketleri üretir |
| `layout_data.py`, `train.py` | LayoutLM girdisi (kayan pencere) ve eğitim |
| `fields.py` | Kelime etiketlerinden alan metni, tarih ve toplam çevirisi |
| `evaluate.py` | Alan F1, CER |
| `extract.py` | `extract_fields(image_path)` |
| `app.py`, `restore.py` | Gradio prototipi ve onarım yuvası |
| `dump_images.py`, `eval_ablation.py` | A0–A4 değerlendirmesi |

---

## A0–A4 ablation değerlendirmesi

Aynı fişler beş koşulda aynı modelden geçirilir: A0 temiz, A1 bozuk, A2 hazır DocRes, A3 DocRes + sınıflandırıcı, A4 ince ayarlı DocRes + sınıflandırıcı.

```bash
python dump_images.py --split val --out ablation/A0_val          # temiz görüntüler
python eval_ablation.py --cond A0 --images ablation/A0_val --meta ablation/meta.csv --split val
python eval_ablation.py --cond A1 --images ablation/A1_val --meta ablation/meta.csv --split val
# ... A2, A3, A4
python eval_ablation.py --summary --split val                    # tek tablo + Hedef 4–6 kontrolü
```

Her koşul klasöründe dosya adı fiş numarasıdır (`X51005268262.png`). `meta.csv` sütunları `id,type,severity[,restore_seconds]`; bütün koşullarda aynı dosya kullanılır. Test kümesi yalnızca `--allow-test` ile çalışır. Sonuçlar: `results/ablation/<split>_<koşul>.json`.

---

## Kaynaklar

- Xu ve ark., *LayoutLM: Pre-training of Text and Layout for Document Image Understanding*, KDD 2020.
- Huang ve ark., *ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction (SROIE)*, ICDAR 2019.
- Zhang ve ark., *DocRes: A Generalist Model Toward Unifying Document Image Restoration Tasks*, CVPR 2024.
