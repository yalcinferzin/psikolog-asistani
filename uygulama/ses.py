"""Sesin söyledikleri: yükseklik, konuşma hızı ve sessizlikler."""
import re

HZ = 16000
SESSIZLIK = 2.5  # saniye


def _orta(x):
    x = sorted(x)
    return x[len(x) // 2] if x else None


def olc(yol, bolumler):
    """Her bölüme danışanın kendi olağanına göre ses farkı (dB) ve hız farkı (%) ekler."""
    import numpy as np
    from faster_whisper.audio import decode_audio
    ses = decode_audio(str(yol), sampling_rate=HZ)
    ham = []
    for b in bolumler:
        parca = ses[int(b["bas"] * HZ):int(b["bit"] * HZ)]
        n = len(parca) // 800
        db = None
        if n:
            guc = np.sqrt(np.mean(parca[:n * 800].reshape(n, 800) ** 2, axis=1))
            canli = guc[guc > max(guc.max() * 0.1, 1e-4)]  # söz arası boşluklar sayılmaz
            if len(canli):
                db = float(20 * np.log10(np.sqrt(np.mean(canli ** 2))))
        sure = b["bit"] - b["bas"]
        hece = len(re.findall(r"[aeıioöuüâîûAEIİOÖUÜ]", b["metin"]))  # Türkçede ünlü sayısı = hece sayısı
        ham.append((db, hece / sure if sure >= 1.2 and hece >= 5 else None))
    for kim in ("danisan", "psikolog"):
        nolar = [i for i, b in enumerate(bolumler) if b.get("konusmaci") == kim]
        o_db, o_hiz = _orta([ham[i][0] for i in nolar if ham[i][0] is not None]), _orta([ham[i][1] for i in nolar if ham[i][1]])
        for i in nolar:
            db, hiz = ham[i]
            bolumler[i]["ses_fark"] = round(db - o_db, 1) if db is not None and o_db is not None else None
            bolumler[i]["hiz_fark"] = round(100 * (hiz / o_hiz - 1)) if hiz and o_hiz else None


def yorumla(bolumler):
    """Kayıtlı ölçümlerden rozetleri ve sessizlikleri çıkarır. Etiket düzeltilince yeniden hesaplanır."""
    sessiz = []
    for i, b in enumerate(bolumler):
        rozet = []
        bosluk = round(b["bas"] - bolumler[i - 1]["bit"], 1) if i else 0
        if bosluk >= SESSIZLIK:
            sessiz.append({"bas": bolumler[i - 1]["bit"], "bit": b["bas"], "i": i, "sure": bosluk})
        if b.get("konusmaci") == "danisan":
            sf, hf = b.get("ses_fark"), b.get("hiz_fark")
            kisik, yavas = sf is not None and sf <= -4, hf is not None and hf <= -18
            if bosluk >= SESSIZLIK:
                rozet.append(f"{int(bosluk + 0.5)} sn sessizlikten sonra")
            if kisik:
                rozet.append("kısık sesle")
            elif sf is not None and sf >= 4:
                rozet.append("yüksek sesle")
            if yavas:
                rozet.append("yavaş")
            elif hf is not None and hf >= 18:
                rozet.append("hızlı")
            # Söz sakin ya da olumlu, ses ise geri çekilmiş.
            b["uyusmaz"] = b.get("duygu") in ("nötr", "umut", "rahatlama", "mutluluk") and (
                (bosluk >= SESSIZLIK) + kisik + yavas >= 2)
        else:
            b["uyusmaz"] = False
        b["rozet"] = rozet
    return sessiz
