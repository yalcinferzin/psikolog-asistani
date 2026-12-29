"""Modelleri aynı 96 sözde yarıştırır ve puanlar."""
import math
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from . import analiz, dosya
from .yaris_sozler import KARAKTERLER

EK = " (düşünerek)"
YER = Path(__file__).resolve().parent.parent / "veri" / "yaris"
KILIT = threading.RLock()
DURUM = {}  # çalışan yarışın ilerlemesi
DUR = threading.Event()
ELE = re.compile(r"embed|rerank|guard|safety|ocr|parse|asr|tts|whisper|parakeet|canary|magpie|translate|reward|retriev|clip|"
                 r"video|image|diffusion|flux|cosmos|detector|decision|vila|neva|fuyu|kosmos|paligemma|bge|e5-|"
                 r"protein|fold|genom|dna|molecul|code|coder|math|voice|audio|speech|transcribe|calibration|pii|"
                 r"content-safety|topic|deplot|riva|physics|weather|biomed|arctic", re.I)

SOZLER = [{"id": f"{k}-{n}", "kisi": kisi, "psikolog": p, "metin": d, "yazar": e}
          for k, (kisi, satirlar) in enumerate(KARAKTERLER, 1) for n, (p, d, e) in enumerate(satirlar, 1)]


def _oku(ad):
    return dosya.oku(YER / ad, {})


def _yaz(ad, veri):
    YER.mkdir(parents=True, exist_ok=True)
    dosya.yaz(YER / ad, veri, 1)


def modeller(ayar):
    """Yarışabilecek modeller: NVIDIA kataloğu ve bilgisayardaki Ollama modelleri."""
    liste, hata = [], None
    if ayar["NVIDIA_API_KEY"]:
        try:
            liste = sorted({m for m in analiz._nvidia_modelleri(ayar["NVIDIA_API_KEY"]) if not ELE.search(m)})
        except httpx.HTTPError:
            hata = "NVIDIA model listesine ulaşılamadı. İnternet bağlantını kontrol et."
    try:
        liste += ["ollama:" + m for m in analiz._ollama_modelleri()]
    except httpx.HTTPError:
        pass
    # Önerilenler: her firmadan, listede bulunan en büyük ya da en yeni görünen model.
    aile = ["nemotron-3-ultra", "nemotron-3.5-super", "nemotron-3.5-lightning", "kimi", "glm", "minimax", "deepseek",
            "qwen", "gpt-oss-120b", "gpt-oss", "mistral-large", "gemma", "llama-3.3-70b", "llama"]
    oneri = []
    for a in aile:
        x = [m for m in liste if a in m.lower() and m not in oneri]
        if x and not (a in ("gpt-oss", "llama") and any(a in m for m in oneri)):
            oneri.append(max(x, key=lambda m: (max([float(b) for b in re.findall(r"(\d+(?:\.\d+)?)b(?![a-z])", m.lower())] or [0]), m)))
    oneri = (oneri + [m for m in liste if m.startswith("ollama:")])[:8]
    # Açık olduğu bilinen modeller öne; kapalı çıkanlar önerilmez. Düşünme kipi yalnızca açık modellerde önerilir.
    gecmis = {k.removesuffix(EK): not v.get("hata") for k, v in _oku("sonuc.json").items()}
    kapali = {k for k, v in _oku("sonuc.json").items() if "açık değil" in (v.get("hata") or "")}
    oneri = [m for m in oneri if m not in kapali]
    dusunen = [m + EK for m in liste if "nemotron" in m.lower() or gecmis.get(m)]
    oneri += [m for m in dusunen if gecmis.get(m.removesuffix(EK)) or "super" in m]
    return {"liste": sorted(liste + dusunen), "oneri": oneri[:12], "hata": hata}


def _model(ayar, ad):
    ayar, ad = {**ayar, "DUSUN": ad.endswith(EK)}, ad.removesuffix(EK)
    if ad.startswith("ollama:"):
        m = analiz.Model({**ayar, "NVIDIA_API_KEY": "", "SAGLAYICI": "ollama", "OLLAMA_MODEL": ad[7:]})
    else:
        m = analiz.Model({**ayar, "SAGLAYICI": "nvidia", "NVIDIA_MODEL": ad})
    m.en_cok, m.sure_siniri, m.toplam_sinir = 3, 90, 300
    return m


def _kisa_hata(h):
    m = str(h)
    if "404" in m or "410" in m:
        return "Bu anahtarla ücretsiz kullanıma açık değil."
    if "429" in m:
        return "İstek sınırına takıldı. Biraz sonra yeniden dene."
    return m[:200]


def yaristir(ayar, adlar):
    try:
        for sira, ad in enumerate(adlar, 1):
            if DUR.is_set():
                break
            DURUM.update(model=ad, sira=sira, toplam=len(adlar), biten=0, sozler=len(SOZLER))
            sonuc, t0 = {"tahmin": {}, "hata": None, "tarih": time.time()}, time.time()

            def karakter(k, model):
                satir = [s for s in SOZLER if s["id"].startswith(f"{k}-")]
                bolumler = [b for s in satir for b in ({"metin": s["psikolog"], "kim": "psikolog"}, {"metin": s["metin"], "kim": "danisan"})]
                nolar = list(range(1, len(bolumler), 2))
                kalan = analiz._parti(model, bolumler, nolar)
                if kalan:
                    analiz._parti(model, bolumler, kalan)
                for s, i in zip(satir, nolar):
                    if bolumler[i].get("duygu"):
                        sonuc["tahmin"][s["id"]] = [bolumler[i]["duygu"], bolumler[i]["yogunluk"]]
                DURUM["biten"] = DURUM.get("biten", 0) + len(satir)
            try:
                model = _model(ayar, ad)
                model.yokla()
                karakter(1, model)  # kapalı model burada hemen anlaşılır, ayarlar (düşünme kipi) oturur
                with ThreadPoolExecutor(1 if ad.startswith("ollama:") else 3) as havuz:
                    isler = [havuz.submit(karakter, k, model) for k in range(2, len(KARAKTERLER) + 1)]
                    for i in isler:
                        if DUR.is_set():
                            for j in isler:
                                j.cancel()
                            break
                        i.result()
                if DUR.is_set():
                    break
                sonuc["sure"] = round(time.time() - t0, 1)
                # Türkçesini karşılaştırmak için herkes aynı görüşmeyi özetler.
                s7 = [s for s in SOZLER if s["id"].startswith("1-")]
                metin = "\n".join(f"{2 * n + 1}. [psikolog, nötr 0/10] {s['psikolog']}\n{2 * n + 2}. [danisan] {s['metin']}" for n, s in enumerate(s7))
                sonuc["ozet"] = str(analiz.json_ayikla(model.sor(analiz.OZET, metin)).get("ozet") or "")
                if len(sonuc["tahmin"]) < len(SOZLER) / 2:
                    sonuc["hata"] = "Sözlerin yarısından çoğuna geçerli cevap veremedi."
            except Exception as h:
                sonuc["hata"] = _kisa_hata(h)
            with KILIT:
                hepsi = _oku("sonuc.json")
                # Geçici bir hata, önceki sağlam sonucu silmesin.
                if not sonuc["hata"] or hepsi.get(ad, {"hata": 1})["hata"]:
                    hepsi[ad] = sonuc
                _yaz("sonuc.json", hepsi)
    finally:
        DURUM.clear()


def baslat(ayar, adlar):
    with KILIT:
        if DURUM:
            return False
        DURUM.update(model=adlar[0], sira=1, toplam=len(adlar), biten=0, sozler=len(SOZLER))
    DUR.clear()
    threading.Thread(target=yaristir, args=(ayar, adlar), daemon=True).start()
    return True


# --- insan etiketleri ---

def etiketler():
    return _oku("etiket.json")


def etiketle(kisi, sid, duygu):
    with KILIT:
        hepsi = etiketler()
        hepsi.setdefault(kisi, {})[sid] = duygu
        _yaz("etiket.json", hepsi)
        return len(hepsi[kisi])


def etiketci_sil(kisi):
    with KILIT:
        hepsi = etiketler()
        hepsi.pop(kisi, None)
        _yaz("etiket.json", hepsi)


def kappa(a, b):
    """Cohen kappa: rastlantıyla beklenenin ötesindeki uyuşma."""
    if not a:
        return None
    n = len(a)
    p = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    e = sum(ca[d] * cb[d] for d in ca) / n ** 2
    return round((p - e) / (1 - e), 2) if e < 1 else 1.0


YETER = 40  # iki kişinin ortak işaretlediği bu kadar söz, insan anahtarı için yeterli


def anahtar():
    """Cevap anahtarı ve nereden geldiği.

    insan: en az iki kişinin işaretlediği sözler, yalnızca onlar puanlanır.
    karma: işaretlenmiş sözlerde insanın, kalanlarda yazarın (yapay zekâ) cevabı.
    gecici: yalnızca yazarın cevapları.
    """
    e = {k: v for k, v in etiketler().items() if v}
    uyum, kisiler = [], list(e)
    for i, a in enumerate(kisiler):
        for b in kisiler[i + 1:]:
            ortak = [s["id"] for s in SOZLER if s["id"] in e[a] and s["id"] in e[b]]
            if ortak:
                x, y = [e[a][q] for q in ortak], [e[b][q] for q in ortak]
                uyum.append({"a": a, "b": b, "ayni": sum(p == q for p, q in zip(x, y)), "n": len(ortak), "kappa": kappa(x, y)})
    oylar = {s["id"]: Counter(v[s["id"]] for v in e.values() if s["id"] in v).most_common() for s in SOZLER}

    def cogunluk(oy):
        return oy[0][0] if oy and (len(oy) == 1 or oy[0][1] > oy[1][1]) else None
    iki = [q for q, oy in oylar.items() if sum(n for _, n in oy) >= 2]
    if len(iki) >= YETER:  # anlaşma çıkmayan söz puanlanmaz
        return {q: cogunluk(oylar[q]) for q in iki if cogunluk(oylar[q])}, "insan", uyum
    return {s["id"]: cogunluk(oylar[s["id"]]) or s["yazar"] for s in SOZLER}, "karma" if e else "gecici", uyum


def yazarla_uyum():
    sonuc = []
    for k, v in etiketler().items():
        x = [s for s in SOZLER if s["id"] in v]
        if x:
            a, b = [v[s["id"]] for s in x], [s["yazar"] for s in x]
            sonuc.append({"ad": k, "ayni": sum(p == q for p, q in zip(a, b)), "n": len(x), "kappa": kappa(a, b)})
    return sonuc


def _aralik(k, n):
    """Wilson %95 güven aralığı."""
    if not n:
        return [0, 0]
    z, p = 1.96, k / n
    o, g = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * max(0, o - g)), round(100 * min(1, o + g))]


def _fark(a, b, cevap):
    """Eşleştirilmiş işaret (McNemar, tam) testi: iki model arasındaki fark rastlantı olabilir mi?"""
    x = sum(a.get(i) == d and b.get(i) != d for i, d in cevap.items())
    y = sum(a.get(i) != d and b.get(i) == d for i, d in cevap.items())
    n = x + y
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0


def puanla():
    cevap, tur, uyum = anahtar()
    metin, n = {s["id"]: s for s in SOZLER}, len(cevap)
    tablo, tahminler = [], {}
    for ad, s in _oku("sonuc.json").items():
        if s.get("hata"):
            tablo.append({"ad": ad, "hata": s["hata"]})
            continue
        t = tahminler[ad] = {i: v[0] for i, v in s["tahmin"].items()}
        dogru = sum(t.get(i) == d for i, d in cevap.items())
        f1 = []
        duygu = {}
        for d in analiz.DUYGULAR:
            tp = sum(t.get(i) == d == c for i, c in cevap.items())
            tum = sum(c == d for c in cevap.values())
            soyledi = sum(t.get(i) == d for i in cevap)
            if tum:
                f1.append(2 * tp / (tum + soyledi))
                duygu[d] = [tp, tum]
        hatalar = [{"id": i, "metin": metin[i]["metin"], "dogru": d, "dedi": t.get(i)} for i, d in cevap.items() if t.get(i) != d]
        karisan = Counter((h["dogru"], h["dedi"]) for h in hatalar if h["dedi"]).most_common(4)
        tablo.append({"ad": ad, "hata": None, "dogru": dogru, "n": n, "yuzde": round(100 * dogru / n, 1) if n else 0, "aralik": _aralik(dogru, n),
                      "yon": round(100 * sum(i in t and analiz.grup(t[i]) == analiz.grup(d) for i, d in cevap.items()) / n) if n else 0,
                      "f1": round(100 * sum(f1) / len(f1)) if f1 else 0, "kappa": kappa(list(cevap.values()), [t.get(i, "yok") for i in cevap]),
                      "bos": sum(i not in t for i in cevap), "sure": s.get("sure"), "ozet": s.get("ozet", ""), "duygu": duygu,
                      "karisan": [{"dogru": a, "dedi": b, "kez": k} for (a, b), k in karisan], "hatalar": hatalar, "tarih": s["tarih"]})
    tablo.sort(key=lambda x: (x["hata"] is not None, -x.get("dogru", 0), -x.get("f1", 0), x["ad"]))
    iyi = [x for x in tablo if not x["hata"]]
    for x in iyi[1:]:
        x["p"] = round(_fark(tahminler[iyi[0]["ad"]], tahminler[x["ad"]], cevap), 3)
    e = etiketler()
    return {"tablo": tablo, "anahtar": tur, "puanlanan": n, "toplam": len(SOZLER), "uyum": uyum, "durum": dict(DURUM) or None,
            "etiketciler": [{"ad": k, "biten": len(v)} for k, v in e.items()],
            "insan_soz": len({q for v in e.values() for q in v}), "yeter": YETER, "yazar_uyum": yazarla_uyum()}


def rapor():
    p = puanla()
    iyi, kotu = [x for x in p["tablo"] if not x["hata"]], [x for x in p["tablo"] if x["hata"]]
    y = ["# Türkçe seans sözlerinde duygu bulma: ücretsiz modellerin karşılaştırması", "",
         f"12 uydurma karakterin {len(SOZLER)} sözü her modele aynı yönergeyle verildi. Modeller 10 duygudan birini seçti.", "", "## Cevap anahtarı", ""]
    if p["anahtar"] == "insan":
        y.append(f"Sözleri {len(p['etiketciler'])} kişi birbirinden bağımsız etiketledi. En az iki kişinin etiketleyip çoğunluğun anlaştığı {p['puanlanan']} söz puanlandı.")
        y += [f"- {u['a']} ve {u['b']}: {u['ayni']}/{u['n']} aynı, Cohen kappa {u['kappa']}" for u in p["uyum"]]
    elif p["anahtar"] == "karma":
        y.append(f"**Karma:** {p['insan_soz']} sözde insan etiketi, kalan {p['toplam'] - p['insan_soz']} sözde sözleri de yazan yapay zekânın etiketi kullanıldı. İki kişi bağımsız etiketleyene kadar sonuçlar ön sonuçtur.")
        y += [f"- {u['ad']} ile yapay zekânın etiketleri: {u['ayni']}/{u['n']} aynı, Cohen kappa {u['kappa']}" for u in p["yazar_uyum"]]
    else:
        y.append("**Geçici:** Etiketler, sözleri de yazan yapay zekânın etiketleridir. En az iki kişi bağımsız etiketleyene kadar sonuçlar kesin sayılmamalıdır.")
    y += ["", "## Sonuç", "", "| Model | Doğru | %95 aralık | Yön doğru | Makro F1 | Kappa | Cevapsız | Süre | Birinciden farkı (p) |", "|---|---|---|---|---|---|---|---|---|"]
    y += [f"| {x['ad']} | {x['dogru']}/{x['n']} (%{x['yuzde']}) | %{x['aralik'][0]}-%{x['aralik'][1]} | %{x['yon']} | {x['f1'] / 100:.2f} | {x['kappa']} | {x['bos']} | {x['sure']} sn | {'' if 'p' not in x else '<0,001' if x['p'] < 0.001 else str(x['p']).replace('.', ',')} |" for x in iyi]
    if iyi:
        y += ["", "## En çok karıştırılan duygular", ""]
        y += [f"- **{x['ad']}**: " + (", ".join(f"{k['dogru']} yerine {k['dedi']} ({k['kez']})" for k in x["karisan"]) or "yok") for x in iyi]
    if kotu:
        y += ["", "## Yarışamayan modeller", ""] + [f"- {x['ad']}: {x['hata']}" for x in kotu]
    y += ["", "## Sınırlar", "", "- Sözler yapaydır; sonuç gerçek terapi seanslarına genellenemez.",
          "- Her söze tek duygu verildi, oysa gerçek sözlerde birden çok duygu bulunabilir.",
          "- Söz sayısı az olduğu için birbirine yakın modellerin sırası rastlantı olabilir (p değeri 0,05'ten büyükse fark güvenilir değildir).",
          "- Her model bir kez çalıştırıldı. Hız, ücretsiz hizmetin o anki yoğunluğuna bağlıdır.", ""]
    return "\n".join(y)


def csv():
    cevap, _, _ = anahtar()
    s = {k: v["tahmin"] for k, v in _oku("sonuc.json").items() if not v.get("hata")}
    e = etiketler()

    def h(x):
        return '"' + str(x).replace('"', '""') + '"'
    satirlar = [["id", "kisi", "psikolog", "danisan", "cevap_anahtari", "yazar"] + [f"insan: {k}" for k in e] + list(s)]
    satirlar += [[x["id"], x["kisi"], x["psikolog"], x["metin"], cevap.get(x["id"], "anlaşma yok"), x["yazar"]] + [e[k].get(x["id"], "") for k in e]
                 + [s[m].get(x["id"], [""])[0] for m in s] for x in SOZLER]
    return "\ufeff" + "\r\n".join(",".join(map(h, r)) for r in satirlar)
