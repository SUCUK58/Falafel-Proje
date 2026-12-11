"""Prototip için onarım (restorasyon) yuvası: app.py bu modülden onarım seçeneklerini alır.

Her seçenek bir fonksiyondur:  fn(PIL.Image RGB) -> PIL.Image
                          ya da fn(PIL.Image RGB) -> (PIL.Image, {"type": "blur", ...})
İkinci biçimde sözlükteki bilgiler (ör. sınıflandırıcının bulduğu bozulma türü) arayüzde gösterilir.

Restorasyon kodu (sınıflandırıcı + DocRes) proje köküne docres_restore.py olarak konunca
otomatik yüklenir. O dosya şunlardan birini tanımlamalı:
    MODES = {"Hazır DocRes (A2)": fn2, "DocRes + sınıflandırıcı (A3)": fn3, ...}
    ya da tek bir  restore(image)  fonksiyonu
Dosya yoksa ya da yüklenemezse yalnızca "Onarım yok" seçeneği kalır; uygulama yine çalışır.
"""
import importlib
import traceback

NONE = "Onarım yok"


def load_restorers():
    """{seçenek adı: fonksiyon ya da None} ve yükleme notu döner."""
    modes = {NONE: None}
    try:
        mod = importlib.import_module("docres_restore")
    except ModuleNotFoundError as e:
        if e.name != "docres_restore":   # dosya var ama içindeki bir paket eksik
            return modes, f"docres_restore.py yüklenemedi: {e}"
        return modes, "Restorasyon modülü (docres_restore.py) henüz eklenmedi."
    except Exception:
        return modes, "docres_restore.py yüklenemedi:\n" + traceback.format_exc(limit=3)
    if hasattr(mod, "MODES"):
        modes.update(mod.MODES)
    elif hasattr(mod, "restore"):
        modes["DocRes"] = mod.restore
    else:
        return modes, "docres_restore.py içinde MODES ya da restore() bulunamadı."
    return modes, f"Restorasyon modülü yüklendi: {', '.join(k for k in modes if k != NONE)}"


def apply(fn, img):
    """Onarımı çalıştırır; (onarılmış görüntü, bilgi sözlüğü) döner."""
    if fn is None:
        return img, {}
    out = fn(img)
    info = {}
    if isinstance(out, tuple):
        out, info = out
    return out.convert("RGB"), dict(info or {})
