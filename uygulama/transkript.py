"""Ses -> zaman damgalı Türkçe metin (Whisper, bu bilgisayarda çalışır)."""
import gc
import os
import re
import site
import sys
from pathlib import Path

from . import konusan

HZ = konusan.HZ


def _cuda_yollari():
    # Windows'ta pip ile gelen CUDA kütüphanelerini bulunur hale getirir.
    if sys.platform != "win32":
        return
    for kok in {*site.getsitepackages(), str(Path(sys.prefix) / "Lib" / "site-packages")}:
        for ad in ("cublas", "cudnn"):
            klasor = Path(kok) / "nvidia" / ad / "bin"
            if klasor.is_dir() and str(klasor) not in os.environ["PATH"]:
                os.environ["PATH"] = str(klasor) + os.pathsep + os.environ["PATH"]
                os.add_dll_directory(str(klasor))


def siralar(parcalar, kimler, en_uzun=25):
    """Aynı kişinin art arda gelen sözlerini birleştirir: [baş, bitiş, kim]. Whisper bir seferde en çok 30 saniye dinler."""
    y = []
    for n, p in enumerate(parcalar):
        kim = kimler[n] if kimler else None
        if y and y[-1][2] == kim and p["bit"] - y[-1][0] <= en_uzun:
            y[-1][1] = p["bit"]
        else:
            y.append([p["bas"], p["bit"], kim])
    return y


UYDURMA = re.compile(r"^\W*(altyazı( m\.?\s?k\.?)?|alt yazı.*|izlediğiniz için teşekkür.*|abone ol.*|bir sonraki videoda görüşmek üzere)\W*$", re.I)


def _calistir(ses, siralar_, model_adi, cihaz, tur, bildir):
    """Her konuşma sırasını ayrı yazıya çevirir: iki kişinin sözü aynı satıra karışamaz."""
    from faster_whisper import WhisperModel
    bildir(f"Whisper {model_adi} yükleniyor (ilk seferde iner, birkaç GB olabilir)", 0.02)
    model = WhisperModel(model_adi, device=cihaz, compute_type=tur)
    bolumler = []
    try:
        for n, (bas, bit, kim) in enumerate(siralar_):
            a = max(0, int((bas - 0.05) * HZ))
            parcalar, _ = model.transcribe(ses[a:int((bit + 0.1) * HZ)], language="tr", vad_filter=False, word_timestamps=True,
                                           condition_on_previous_text=False, beam_size=5)
            kelimeler = []
            for p in parcalar:
                if UYDURMA.match(p.text):  # sessizlikte uydurulan altyazı kalıpları
                    continue
                for k in p.words or []:
                    x = (max(bas, k.start + a / HZ), min(bit, k.end + a / HZ), k.word)
                    sade = re.sub(r"\W", "", k.word).lower()
                    if kelimeler and x[1] - x[0] < 0.06 and sade == re.sub(r"\W", "", kelimeler[-1][2]).lower():
                        continue  # aynı kelimenin süresiz tekrarı
                    kelimeler.append(x)
            for b in bolumle(kelimeler):
                bolumler.append(b if kim is None else b | {"ses_no": int(kim)})
            bildir("Ses metne çevriliyor", (n + 1) / len(siralar_))
        return bolumler
    finally:
        del model
        gc.collect()  # ekran kartı belleği duygu modeline kalsın


def bolumle(kelimeler):
    """Bir konuşma sırasını kısa bölümlere ayırır: cümle sonu ya da uzun duraklama."""
    bolumler, su_an = [], []

    def kapat():
        metin = "".join(k[2] for k in su_an).strip()
        if metin:
            bolumler.append({"bas": round(su_an[0][0], 2), "bit": round(max(su_an[-1][1], su_an[0][0] + 0.1), 2), "metin": metin})
        su_an.clear()

    for n, k in enumerate(kelimeler):
        su_an.append(tuple(k))
        soz, sure = k[2].strip(), k[1] - su_an[0][0]
        ara = kelimeler[n + 1][0] - k[1] if n + 1 < len(kelimeler) else 0
        bitti = soz.endswith((".", "!", "?", "…")) and not re.fullmatch(r"\d+\.", soz)
        if (bitti and (soz.endswith("?") or sure >= 4 or ara >= 0.35)) or ara >= 1 or sure >= 15:
            kapat()
    kapat()
    return bolumler


def cevir(yol, model_adi, bildir):
    """Önce sesten kimin ne zaman konuştuğunu bulur, sonra her konuşmayı ayrı yazıya çevirir."""
    _cuda_yollari()
    import ctranslate2
    from faster_whisper.audio import decode_audio
    bildir("Konuşanlar seslerinden ayrılıyor", 0.01)
    ses = decode_audio(str(yol), sampling_rate=HZ)
    parcalar = konusan.parcala(ses)
    sira = siralar(parcalar, konusan.ayir(ses, parcalar)) if parcalar else []
    sure, uyari = len(ses) / HZ, None
    if ctranslate2.get_cuda_device_count() > 0:
        try:
            return _calistir(ses, sira, model_adi, "cuda", "int8_float16", bildir), sure, f"{model_adi}, ekran kartı", None
        except RuntimeError as h:
            uyari = f"Ekran kartı kullanılamadı, işlemciyle devam edildi: {str(h)[:200]}"
    return _calistir(ses, sira, "small", "cpu", "int8", bildir), sure, "small, işlemci", uyari or "NVIDIA ekran kartı bulunamadı, küçük model kullanıldı."
