"""Konuşanı sesinden ayırır. Her sözün ses izi çıkarılır, izler iki kişiye bölünür.

Ses izi modeli: Resemblyzer (Resemble AI, Apache 2.0), numpy'ye taşındı.
"""
from pathlib import Path

import numpy as np

HZ = 16000
KARE = 160  # modelin baktığı pencere: 1,6 saniye
_model = None


def _yukle():
    global _model
    if _model is None:
        with np.load(Path(__file__).with_name("ses_izi.npz")) as z:
            _model = {k: z[k].astype(np.float32) for k in z.files}
        # Slaney mel süzgeci (librosa varsayılanı)
        def mel(f):
            f = np.asarray(f, float)
            return np.where(f < 1000, f / (200 / 3), 15 + np.log(np.maximum(f, 1) / 1000) / (np.log(6.4) / 27))

        def hz(m):
            return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
        n = hz(np.linspace(mel(0), mel(HZ / 2), 42))
        f = np.linspace(0, HZ / 2, 201)
        _model["suzgec"] = np.array([np.maximum(0, np.minimum((f - n[i]) / (n[i + 1] - n[i]), (n[i + 2] - f) / (n[i + 2] - n[i + 1])))
                                     * 2 / (n[i + 2] - n[i]) for i in range(40)], dtype=np.float32)
    return _model


def mel(ses):
    m = _yukle()
    x = np.pad(ses, 200)
    k = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    pencere = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)
    return (np.abs(np.fft.rfft(k * pencere, axis=1)) ** 2).astype(np.float32) @ m["suzgec"].T


def izler(pencereler):
    """(n, 160, 40) -> (n, 256) birim ses izi."""
    m, cikti = _yukle(), []
    for b in range(0, len(pencereler), 256):
        x = pencereler[b:b + 256]
        for k in range(3):
            wi, wh = m[f"lstm_weight_ih_l{k}"].T, m[f"lstm_weight_hh_l{k}"].T
            sabit = m[f"lstm_bias_ih_l{k}"] + m[f"lstm_bias_hh_l{k}"]
            h = c = np.zeros((len(x), 256), np.float32)
            y = np.empty((len(x), x.shape[1], 256), np.float32)
            giris = x @ wi + sabit
            for t in range(x.shape[1]):
                i, f, g, o = np.split(np.clip(giris[:, t] + h @ wh, -60, 60), 4, axis=1)
                c = c / (1 + np.exp(-f)) + np.tanh(g) / (1 + np.exp(-i))
                h = np.tanh(c) / (1 + np.exp(-o))
                y[:, t] = h
            x = y
        e = np.maximum(0, h @ m["linear_weight"].T + m["linear_bias"])
        cikti.append(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
    return np.concatenate(cikti)


def parcala(ses, sessiz=0.45, en_uzun=14.0):
    """Sesi duraklamalardan böler. Yazıya bakmaz: yazıya çeviren model yanılsa da konuşanlar karışmaz."""
    kare = HZ // 50  # 20 ms
    n = len(ses) // kare
    if not n:
        return []
    db = 20 * np.log10(np.sqrt(np.mean(ses[:n * kare].reshape(n, kare) ** 2, axis=1)) + 1e-6)
    zemin, tepe = np.percentile(db, 5), np.percentile(db, 95)
    sesli = db > max(zemin + 0.35 * (tepe - zemin), tepe - 38) if tepe - zemin > 6 else np.ones(n, bool)
    kenar = np.flatnonzero(np.diff(np.concatenate([[0], sesli.astype(int), [0]])))
    aralik = [[a, b] for a, b in zip(kenar[::2], kenar[1::2])]
    parca = []
    for a, b in aralik:
        if parca and (a - parca[-1][1]) / 50 < sessiz:
            parca[-1][1] = b
        else:
            parca.append([a, b])
    parca = [p for p in parca if p[1] - p[0] >= 8]  # 0,16 saniyeden kısa tıkırtılar
    y = []
    while parca:  # ara vermeden konuşulan uzun yeri en sessiz noktasından böl
        a, b = parca.pop(0)
        if (b - a) / 50 > en_uzun:
            u = np.convolve(db[a:b], np.ones(9) / 9, "same")
            orta = slice(100, len(u) - 100)
            k = a + 100 + int(np.argmin(u[orta]))
            parca[:0] = [[a, k], [k, b]]
        else:
            y.append({"bas": round(max(0, a / 50 - 0.08), 2), "bit": round(min(len(ses) / HZ, b / 50 + 0.12), 2), "metin": ""})
    return y


def _bolum_izleri(ses, bolumler):
    pencereler, sahip = [], []
    for n, b in enumerate(bolumler):
        p = ses[int(b["bas"] * HZ):int(b["bit"] * HZ)]
        if len(p) < HZ * 0.25:
            continue
        guc = np.sqrt(np.mean(p ** 2)) + 1e-9
        p = p * (10 ** (-30 / 20) / guc)  # modelin alıştığı ses düzeyi
        m = mel(p)
        sesli = m.sum(1)
        m = m[sesli > np.percentile(sesli, 90) * 0.01]  # söz arası boşlukları at
        if len(m) < 20:
            continue
        if len(m) < KARE:
            m = np.tile(m, (KARE // len(m) + 1, 1))[:KARE]
        for a in sorted({*range(0, len(m) - KARE + 1, 77), len(m) - KARE}):
            pencereler.append(m[a:a + KARE])
            sahip.append(n)
    if not pencereler:
        return {}
    e, sahip = izler(np.array(pencereler)), np.array(sahip)
    sonuc = {}
    for n in set(sahip.tolist()):
        v = e[sahip == n].mean(0)
        sonuc[n] = v / np.linalg.norm(v)
    return sonuc


def _birim(v):
    return v / (np.linalg.norm(v) + 1e-9)


def ayir(ses, bolumler, esik=0.77):
    """Her bölüm için 0 ya da 1. İki ayrı ses bulunamazsa None döner."""
    iz = _bolum_izleri(ses, bolumler)
    uzun = [n for n in iz if bolumler[n]["bit"] - bolumler[n]["bas"] >= 1.5]
    if len(uzun) < 4:
        uzun = list(iz)
    if len(uzun) < 2:
        return None
    x = np.array([iz[n] for n in uzun])
    agirlik = np.array([min(8, bolumler[n]["bit"] - bolumler[n]["bas"]) for n in uzun])
    en_iyi = None
    benzer = x @ x.T
    adaylar = np.dstack(np.unravel_index(np.argsort(benzer, axis=None)[:60:2], benzer.shape))[0]
    for a, b in adaylar:
        m = np.array([x[a], x[b]])
        for _ in range(25):
            k = np.argmax(x @ m.T, axis=1)
            if len(set(k.tolist())) < 2:
                break
            yeni = np.array([_birim((x[k == j] * agirlik[k == j, None]).sum(0)) for j in (0, 1)])
            if np.allclose(yeni, m):
                break
            m = yeni
        if len(set(k.tolist())) < 2:
            continue
        puan = float((np.max(x @ m.T, axis=1) * agirlik).sum())
        if en_iyi is None or puan > en_iyi[0]:
            en_iyi = (puan, m)
    if en_iyi is None:
        return None
    m = en_iyi[1]
    ayir.benzerlik = float(m[0] @ m[1])
    if ayir.benzerlik > esik:
        return None
    sonuc = []
    for n, b in enumerate(bolumler):
        puan = m @ iz[n] if n in iz else np.zeros(2)
        kim = int(np.argmax(puan))
        if abs(puan[0] - puan[1]) <= 0.02 or (b["bit"] - b["bas"] < 0.7 and abs(puan[0] - puan[1]) <= 0.05):  # çok kısa söz: konuşmanın akışına bak
            sonra = bolumler[n + 1] if n + 1 < len(bolumler) else None
            if sonra and n + 1 in iz and sonra["bas"] - b["bit"] < 0.55 and sonra["bit"] - sonra["bas"] >= 1 \
                    and (n == 0 or b["bas"] - bolumler[n - 1]["bit"] > sonra["bas"] - b["bit"]):
                kim = int(np.argmax(m @ iz[n + 1]))  # hemen ardından gelen sözle aynı kişi
            elif abs(puan[0] - puan[1]) <= 0.02 and sonuc:
                kim = 1 - sonuc[-1] if bolumler[n - 1]["metin"].rstrip().endswith("?") else sonuc[-1]
        sonuc.append(kim)
    return sonuc
