import hashlib
import json
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import analiz, dosya, konusan, simulator, ornek, rapor, transkript, yaris
from . import ses as sesler

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri"
VERI.mkdir(exist_ok=True)
UZANTILAR = {".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".webm", ".mp4", ".aac"}

app = FastAPI(title="Psikolog Asistanı", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
ISLER = {}  # çalışan işlerin ilerlemesi
SURUM = 4  # analiz yöntemi değişince artar; eski seanslarda uyarı çıkar
YAZI_SURUM = 2  # sesi yazıya çevirme yöntemi; değişince yeniden analizde yazı da yenilenir
OZET_SURUM = 2  # özetin yazılışı değişince artar; açılışta eskiler yenilenir
KUYRUK = queue.Queue()  # ekran kartında aynı anda tek iş
YAZ = threading.RLock()  # oku, değiştir, yaz adımları bölünmesin
DIZI = threading.Lock()
HAZIRLIK = threading.Lock()
YORUM = threading.Lock()  # aynı yorum iki kez yazdırılmasın


@app.middleware("http")
async def yalniz_kendi_sayfasi(istek: Request, devam):
    """Tarayıcıda açık başka bir site bu uygulamaya kayıt ekletemesin, seans değiştiremesin."""
    kaynak = istek.headers.get("origin")
    if istek.method not in ("GET", "HEAD") and kaynak and urlsplit(kaynak).hostname not in ("127.0.0.1", "localhost"):
        return JSONResponse({"detail": "Bu istek uygulamanın kendi sayfasından gelmiyor."}, 403)
    return await devam(istek)


def secimler():
    """Hangi işte hangi model: analiz = duygu bulma, özet, yorum ve hazırlık; metin = soru kutusu ve yedek."""
    v = dosya.oku(VERI / "model.json", {})
    return {"analiz": v.get("analiz") or v.get("model"), "metin": v.get("metin") or v.get("model")}


def ayarlar(is_="metin"):
    d = {"NVIDIA_API_KEY": "", "SAGLAYICI": "otomatik", "NVIDIA_MODEL": "", "OLLAMA_MODEL": "", "WHISPER_MODEL": "large-v3"}
    env = KOK / "ayarlar.env"
    if env.exists():
        d.update({k: v.strip() for k, v in dotenv_values(env, encoding="utf-8-sig").items() if v and v.strip()})
    ad = secimler()[is_]  # yarıştan seçilen model
    if ad:
        d["DUSUN"] = ad.endswith(yaris.EK)
        ad = ad.removesuffix(yaris.EK)
        if ad.startswith("ollama:"):
            d.update(SAGLAYICI="ollama", OLLAMA_MODEL=ad[7:])
        else:
            d.update(SAGLAYICI="nvidia", NVIDIA_MODEL=ad)
    return d


def klasor(sid):
    if not re.fullmatch(r"[0-9a-f]{12}", sid) or not (VERI / sid / "seans.json").exists():
        raise HTTPException(404, "Seans bulunamadı.")
    return VERI / sid


def oku(sid):
    return dosya.oku(klasor(sid) / "seans.json")


def yaz(s):
    dosya.yaz(VERI / s["id"] / "seans.json", s, 1)


def tum_seanslar():
    hepsi = []
    for f in VERI.glob("*/seans.json"):
        try:
            hepsi.append(dosya.oku(f))
        except (OSError, ValueError):  # bozuk ya da o anda silinen tek dosya bütün listeyi düşürmesin
            if f.exists():
                print(f"Okunamayan seans atlandı: {f}")
    return hepsi


@contextmanager
def duzenle(sid, mesaj):
    """Seansı kilitleyip verir, iş bitince kaydeder. Analiz sürerken dokunulmaz."""
    with YAZ:
        s = oku(sid)
        if sid in ISLER:
            raise HTTPException(409, mesaj)
        yield s
        yaz(s)


def yeni(ad, ses, ornek_mi):
    s = {"id": uuid.uuid4().hex[:12], "ad": ad[:120] or "Adsız seans", "tarih": time.time(), "ses": ses, "ornek": ornek_mi,
         "sure": None, "bolumler": [], "analizli": False, "ozet": None, "hata": None, "uyari": None}
    (VERI / s["id"]).mkdir()
    return s


def ai_isaretleri(s):
    gorulen = {}
    for a in (s.get("ozet") or {}).get("anlar", []):
        gorulen.setdefault(a["i"], {"i": a["i"], "not": a["not"][:300], "ai": True})
    return list(gorulen.values())


ACIK = {}  # en son ne zaman cevap verdi
KAPALI = {}  # cevap vermeyen modele 10 dakika boyunca yeniden sorulmaz


def yazici():
    """Özet, yorum ve hazırlığı yazan model: analiz modeli, o kapalıysa soru modeli."""
    ad = secimler()["analiz"]
    if ad == secimler()["metin"] or time.time() - KAPALI.get(ad, 0) < 600:
        return analiz.Model(ayarlar())

    def kapandi():
        KAPALI[ad] = time.time()
        ACIK.pop(ad, None)
    asil = analiz.Model(ayarlar("analiz"))
    asil.en_cok, asil.sure_siniri, asil.toplam_sinir = 2, 75, 240
    try:
        if time.time() - ACIK.get(ad, 0) > 120:  # az önce cevap verdiyse yeniden yoklama
            asil.yokla(30)
            ACIK[ad] = time.time()
    except analiz.AnalizHatasi:
        kapandi()
        return analiz.Model(ayarlar())
    return analiz.Yedekli(asil, lambda: analiz.Model(ayarlar()), kapandi)


def duygu_analizi(s, metin_modeli, bildir):
    """Duyguları analiz modeliyle bulur; o cevap vermezse soru ve özet modeline geçer."""
    ayar = ayarlar("analiz")
    ayri = secimler()["analiz"] != secimler()["metin"]
    s["model_notu"] = None
    if ayri:
        ad = secimler()["analiz"]
        try:
            if time.time() - KAPALI.get(ad, 0) < 600:
                raise analiz.AnalizHatasi("kapalı")
            model = analiz.Model(ayar)
            model.en_cok, model.sure_siniri, model.toplam_sinir = 2, 75, 300
            bildir("Duygu modeline ulaşılıyor", 0)
            model.yokla()
            eksik = analiz.duygulari_bul(model, s["bolumler"], bildir)
            KAPALI.pop(ad, None)
            return model, eksik
        except analiz.AnalizHatasi:
            KAPALI.setdefault(ad, time.time())
            if time.time() - KAPALI[ad] >= 600:
                KAPALI[ad] = time.time()
            s["model_notu"] = f"{ad.split('/')[-1]} cevap vermediği için duyguları yedek model buldu."
            bildir("Yedek modele geçildi, duygular çözümleniyor", 0)
    return metin_modeli, analiz.duygulari_bul(metin_modeli, s["bolumler"], bildir)


def ozet_yaz(s, model, oto=False):
    yeni_ozet = analiz.ozetle(model, s["bolumler"])
    eski = s.get("ozet") or {}
    s["ozet_notu"] = None if yeni_ozet["ozet"] or oto else "Model özet yazamadı. Biraz sonra yeniden dene."
    iyi_yazar = secimler()["analiz"] == secimler()["metin"] or (isinstance(model, analiz.Yedekli) and not model.yedekte)
    if iyi_yazar and yeni_ozet["ozet"]:
        s["ozet_surum"] = OZET_SURUM
    if eski.get("ozet") and (not yeni_ozet["ozet"] or (oto and not iyi_yazar and not analiz.yabanci(eski))):
        s["ozet"] = analiz.turkce(s["ozet"])  # yenisi çıkmadıysa eldeki kalsın
    else:
        s["ozet"], s["ozet_modeli"] = yeni_ozet, model.ad
        # Kişinin kendi işaretleri kalır, yapay zekânınkiler yenilenir.
        kendi = [m for m in s.get("isaretler", []) if not m["ai"]]
        var = {m["i"] for m in kendi}
        s["isaretler"] = kendi + [m for m in ai_isaretleri(s) if m["i"] not in var]
    yaz(s)


def onar():
    """Açılışta, eski yöntemle yazılmış özetleri bir kez yeniler. Yazan model kapalıysa sonraki açılışta yeniden dener."""
    for s in tum_seanslar():
        o = s.get("ozet")
        if s["analizli"] and not s.get("hata") and o is not None and s.get("ozet_surum", 1) < OZET_SURUM:
            try:
                baslat(s, lambda t: t.update(yalniz_ozet=True, ozet_oto=True))
            except HTTPException:  # zaten sırada
                pass


def tasi(s, eski):
    """Yazı yenilenince kişinin kendi işaretleri ve elle yaptığı psikolog, danışan seçimi zamanlarına göre yeni bölümlere geçer."""
    def ortak(a, b):
        return min(a["bit"], b["bit"]) - max(a["bas"], b["bas"])
    yeni, s["olculdu"] = s["bolumler"], False
    isaretler = {}
    for m in s.get("isaretler", []):
        if yeni and not m["ai"] and m["i"] < len(eski):
            i = max(range(len(yeni)), key=lambda j: ortak(eski[m["i"]], yeni[j]))
            isaretler.setdefault(i, m | {"i": i})
    s["isaretler"] = [isaretler[i] for i in sorted(isaretler)]
    if s.get("rol_elle"):
        for b in yeni:
            e = max(eski, key=lambda q: ortak(q, b))
            if e.get("kim"):
                b["kim"] = e["kim"]


def isle(sid):
    def bildir(metin, oran=None):
        ISLER[sid] = {"adim": metin, "oran": oran}
    try:
        s = oku(sid)
        if s.pop("yalniz_ozet", False):
            bildir("Özet yazılıyor", 1)
            ozet_yaz(s, yazici(), s.pop("ozet_oto", False))
            return
        k = VERI / sid
        if s["ornek"] and not (k / s["ses"]).exists():
            bildir("Yapay seans seslendiriliyor (internet gerekir)")
            s["gercek"] = ornek.uret(k / s["ses"], s.get("hafta", 1), s.get("ornek_kisi", "Elif"))
            yaz(s)
        if not s["bolumler"] or s.get("yazi_surum", 1) < YAZI_SURUM:
            eski, sonuc = s["bolumler"], transkript.cevir(k / s["ses"], ayarlar()["WHISPER_MODEL"], bildir)
            s["bolumler"], s["sure"], s["whisper"], s["uyari"] = sonuc
            s["yazi_surum"] = YAZI_SURUM
            if eski:
                tasi(s, eski)
            if not s["bolumler"]:
                raise analiz.AnalizHatasi("Kayıtta konuşma bulunamadı.")
            yaz(s)
        bildir("Duygu modeli hazırlanıyor", 0)
        model = analiz.Model(ayarlar())
        bildir("Konuşanlar seslerinden ayrılıyor", 0)
        konusanlari_ayir(s, model)
        duygu_modeli, s["analiz_edilemeyen"] = duygu_analizi(s, model, bildir)
        bildir("Ses ve sessizlikler ölçülüyor", 1)
        ses_olc(s)
        for b in s["bolumler"]:
            b["yogunluk_ai"], b["konusmaci_ai"] = b["yogunluk"], b["konusmaci"]
        s["analizli"], s["model"], s["surum"] = True, duygu_modeli.ad, SURUM
        yaz(s)
        bildir("Özet yazılıyor", 1)
        s["model"] = duygu_modeli.ad
        ozet_yaz(s, yazici())
    except Exception as h:
        if not isinstance(h, analiz.AnalizHatasi):
            traceback.print_exc()
        try:
            s = oku(sid)
            oto = s.pop("ozet_oto", False)
            yalniz_ozet = s.pop("yalniz_ozet", False)
            mesaj = str(h) if isinstance(h, analiz.AnalizHatasi) else f"{type(h).__name__}: {str(h)[:300]}"
            if yalniz_ozet:  # duygular sağlam, seans yarım kalmış sayılmasın
                s["ozet_notu"] = None if oto else f"Özet yazılamadı. {mesaj}"
            else:
                s["hata"] = mesaj
            yaz(s)
        except Exception:  # seans silinmiş ya da disk dolu olabilir
            traceback.print_exc()
    finally:
        ISLER.pop(sid, None)


def isci():
    while True:
        isle(KUYRUK.get())


threading.Thread(target=isci, daemon=True).start()


def konusanlari_ayir(s, model):
    kimler = [b.get("ses_no") for b in s["bolumler"]]
    if None in kimler or len(set(kimler)) < 2:  # yazıya çevrilirken iki ayrı ses bulunamamış
        kimler = None
        try:
            from faster_whisper.audio import decode_audio
            kimler = konusan.ayir(decode_audio(str(VERI / s["id"] / s["ses"]), sampling_rate=konusan.HZ), s["bolumler"])
        except Exception:  # ses izi çıkarılamazsa eski yöntem: metinden tahmin
            traceback.print_exc()
    s["konusan_yontemi"] = "ses" if kimler else "metin"
    if kimler:
        analiz.rolleri_ver(model, s["bolumler"], kimler)
    elif not s.get("rol_elle"):
        for b in s["bolumler"]:
            b.pop("kim", None)


def ses_olc(s):
    yol = VERI / s["id"] / s["ses"]
    if yol.exists():
        try:
            sesler.olc(yol, s["bolumler"])
        except Exception:  # ölçüm yapılamazsa analiz yine de tamamlansın
            traceback.print_exc()
        s["olculdu"] = True


def danisani(s):
    return s.get("danisan", "Elif" if s["ornek"] else "")


def baslat(s, degistir=None):
    sid = s["id"]
    with YAZ:
        if sid in ISLER:
            raise HTTPException(409, "Bu seans zaten işleniyor.")
        if (VERI / sid / "seans.json").exists():
            s = oku(sid)  # arada kaydedilmiş not ya da düzeltme ezilmesin
        s.pop("yalniz_ozet", None)
        s.pop("ozet_oto", None)
        if degistir:
            degistir(s)
        s["hata"] = None
        yaz(s)
        ISLER[sid] = {"adim": "Sırada bekliyor", "oran": None}
    KUYRUK.put(sid)
    return {"id": sid}


@app.get("/")
def sayfa():
    return FileResponse(KOK / "web" / "index.html")


@app.get("/api/durum")
def durum():
    try:
        tur, modeller = analiz.saglayici_sec(ayarlar())
        return {"hazir": True, "saglayici": tur, "model": modeller[0]}
    except analiz.AnalizHatasi as h:
        return {"hazir": False, "mesaj": str(h)}


@app.get("/api/seans")
def liste():
    hepsi = []
    for s in tum_seanslar():
        hepsi.append({k: s[k] for k in ("id", "ad", "tarih", "sure", "analizli")} | {"danisan": danisani(s), "is": s["id"] in ISLER})
    return sorted(hepsi, key=lambda s: -s["tarih"])


@app.post("/api/seans")
def yukle(kayit: UploadFile = File(alias="dosya"), ad: str = Form(""), danisan: str = Form("")):
    uzanti = Path(kayit.filename or "").suffix.lower()
    if uzanti not in UZANTILAR:
        raise HTTPException(400, "Bu dosya türü desteklenmiyor. MP3, WAV, M4A, OGG ya da FLAC yükle.")
    s = yeni(ad.strip() or Path(kayit.filename).stem, "ses" + uzanti, False)
    s["danisan"] = danisan.strip()[:60]
    with open(VERI / s["id"] / s["ses"], "wb") as f:
        shutil.copyfileobj(kayit.file, f)
    return baslat(s)


def ornek_yap(kisi, hafta, tarih, danisan=None):
    s = yeni(f"{kisi}, {hafta}. seans", "ses.wav", True)
    s.update(danisan=kisi if danisan is None else danisan, ornek_kisi=kisi, hafta=hafta, tarih=tarih)
    return baslat(s)


@app.get("/api/ornekler")
def ornekler():
    return [{"kisi": k, "tanitim": v["tanitim"], "hafta": len(v["haftalar"])} for k, v in ornek.KISILER.items()]


@app.post("/api/ornek")
def ornek_seans():
    # Elif'in hikâyesi zaten varsa bu tek seans onun gelişimine karışmaz.
    var = any(danisani(s) == "Elif" for s in tum_seanslar())
    return ornek_yap("Elif", 1, time.time(), "" if var else "Elif")


class OrnekKisi(BaseModel):
    kisi: str = "Elif"


@app.post("/api/ornek-dizi")
def ornek_dizi(d: OrnekKisi = OrnekKisi()):
    """Bir yapay danışanın bütün haftaları. Daha önce oluşturulmuş haftalar yeniden yapılmaz."""
    with DIZI:  # iki kez basılırsa haftalar çift oluşmasın
        return dizi_kur(d.kisi)


def dizi_kur(kisi):
    if kisi not in ornek.KISILER:
        raise HTTPException(400, "Böyle bir yapay danışan yok.")
    son = len(ornek.KISILER[kisi]["haftalar"])
    simdi, var = time.time(), {}
    for s in tum_seanslar():
        if s["ornek"] and danisani(s) == kisi:
            hafta = s.get("hafta", 1)
            eski = var.get(hafta)
            if eski is None or (s["analizli"], -s["tarih"]) > (eski["analizli"], -eski["tarih"]):
                var[hafta], s = s, eski
            if s is not None and s["id"] not in ISLER:  # aynı haftanın kopyası gelişimi bozmasın
                with duzenle(s["id"], "Seans işleniyor.") as t:
                    t["danisan"] = ""
    sira = [var[h]["tarih"] for h in sorted(var)]
    if len(var) == son and sira == sorted(sira) and all(s["analizli"] for s in var.values()):
        return {"danisan": kisi}
    for hafta in range(1, son + 1):
        tarih = simdi - (son - hafta) * 7 * 86400
        if hafta in var:
            s = var[hafta]
            if s["id"] not in ISLER:
                yeni_bilgi = dict(danisan=kisi, hafta=hafta, tarih=tarih, ad=f"{kisi}, {hafta}. seans")
                if s["analizli"]:
                    with duzenle(s["id"], "Seans işleniyor.") as t:
                        t.update(yeni_bilgi)
                else:
                    baslat(s, lambda t, b=yeni_bilgi: t.update(b))  # yarım kalmış haftayı tamamla
        else:
            ornek_yap(kisi, hafta, tarih)
    return {"danisan": kisi}


@app.get("/api/seans/{sid}")
def getir(sid: str):
    s = oku(sid)
    s["is"] = ISLER.get(sid)
    s.setdefault("isaretler", ai_isaretleri(s))  # eski seanslar
    if s.get("gercek") and s["analizli"]:
        s["karsilastirma"] = analiz.karsilastir(s["gercek"], s["bolumler"])
    s.pop("gercek", None)
    s["danisan"] = danisani(s)
    s["eski"] = s["analizli"] and s.get("surum", 1) < SURUM
    if s["analizli"] and not s["is"]:
        if not s.get("olculdu"):  # eski seanslar
            with YAZ:
                t = oku(sid)
                ses_olc(t)
                yaz(t)
            s["bolumler"] = t["bolumler"]
        s["sessizlikler"] = sesler.yorumla(s["bolumler"])
        s["donum"] = analiz.donum_noktalari(s["bolumler"])
    s["ses_var"] = (VERI / sid / s["ses"]).exists()
    return s


@app.get("/api/seans/{sid}/ses")
def ses(sid: str):
    yol = klasor(sid) / oku(sid)["ses"]
    if not yol.exists():
        raise HTTPException(404, "Ses henüz hazır değil.")
    return FileResponse(yol)


@app.post("/api/seans/{sid}/analiz")
def tekrar(sid: str, bastan: bool = False):
    """bastan: ses de yeniden yazıya çevrilir (küçük modelle çevrilmiş kayıtlar için)."""
    def sifirla(s):
        for b in s["bolumler"]:
            b.pop("kim", None)
        s.update(bolumler=[], isaretler=[], analizli=False, ozet=None, olculdu=False, rol_elle=False)
    return baslat(oku(sid), sifirla if bastan else None)


@app.post("/api/seans/{sid}/ozet")
def ozet_yenile(sid: str):
    """Duygulara dokunmadan yalnızca özeti yeniden yazar."""
    if not oku(sid)["analizli"]:
        raise HTTPException(409, "Önce analiz tamamlanmalı.")
    return baslat(oku(sid), lambda t: t.update(yalniz_ozet=True))


@app.post("/api/seans/{sid}/roller")
def rolleri_cevir(sid: str):
    """Psikolog ile danışan ters atandıysa yerlerini değiştirip duyguları yeniden çıkarır."""
    def cevir(s):
        for b in s["bolumler"]:
            if b.get("konusmaci"):
                b["kim"] = "danisan" if b["konusmaci"] == "psikolog" else "psikolog"
        s["rol_elle"] = True  # yeniden analizde de bu karar geçerli
        s.pop("rol_ters", None)
    return baslat(oku(sid), cevir)


class Duzeltme(BaseModel):
    duygu: str
    yogunluk: int = Field(ge=0, le=10)
    konusmaci: str


@app.patch("/api/seans/{sid}/bolum/{i}")
def duzelt(sid: str, i: int, d: Duzeltme):
    if d.duygu not in analiz.DUYGULAR or d.konusmaci not in ("psikolog", "danisan"):
        raise HTTPException(400, "Geçersiz değer.")
    with duzenle(sid, "Analiz sürerken düzeltme yapılamaz.") as s:
        if not 0 <= i < len(s["bolumler"]):
            raise HTTPException(404, "Bölüm yok.")
        psi = d.konusmaci == "psikolog"  # yalnızca danışanın duygusu izlenir
        s["bolumler"][i].update(duygu="nötr" if psi else d.duygu, yogunluk=0 if psi else d.yogunluk, konusmaci=d.konusmaci, duzeltildi=True)
    s["sessizlikler"] = sesler.yorumla(s["bolumler"])
    return {"bolumler": s["bolumler"], "sessizlikler": s["sessizlikler"], "donum": analiz.donum_noktalari(s["bolumler"])}


class Bilgi(BaseModel):
    ad: str = Field(min_length=1, max_length=120)
    danisan: str = Field("", max_length=60)
    tarih: float = Field(ge=0, le=4102444800)


@app.patch("/api/seans/{sid}")
def bilgi_degistir(sid: str, d: Bilgi):
    with duzenle(sid, "Seans işlenirken değiştirilemez.") as s:
        eski = danisani(s)
        s.update(ad=d.ad.strip() or s["ad"], danisan=d.danisan.strip(), tarih=d.tarih)
    if eski and not any(danisani(x) == eski for x in tum_seanslar()):
        yorum_sil(eski)
    return {"tamam": True}


def yorum_sil(ad):
    with YAZ:
        for tur in ("gelisim", "hazirlik"):
            hepsi = yorumlar(tur)
            if hepsi.pop(ad, None):
                dosya.yaz(VERI / f"{tur}.json", hepsi)


def danisan_seanslari(ad):
    return sorted((s for s in tum_seanslar() if s["analizli"] and danisani(s) == ad), key=lambda s: s["tarih"])


def imza(seanslar):
    veri = [[s["id"], s["tarih"], [[b["metin"], b.get("duygu"), b.get("yogunluk"), b.get("konusmaci")] for b in s["bolumler"]]] for s in seanslar]
    veri.append("yorum-6")  # yorumun biçimi değişince eskisi yenilensin
    return hashlib.sha256(json.dumps(veri).encode()).hexdigest()


def yorumlar(ad="gelisim"):
    return dosya.oku(VERI / f"{ad}.json", {})


@app.get("/api/danisanlar")
def danisanlar():
    """Açılış ekranı: her danışanın son görüşmesi, seyri ve sıradaki seansta sorulacaklar."""
    gruplar, hazir = {}, yorumlar("hazirlik")
    for s in sorted(tum_seanslar(), key=lambda s: s["tarih"]):
        gruplar.setdefault(danisani(s), []).append(s)
    y = []
    for ad, hepsi in gruplar.items():
        x = [s for s in hepsi if s["analizli"]]
        h = hazir.get(ad) if ad and x else None
        guncel = bool(h and h["imza"] == imza(x))
        seyir = []
        for s in x[-8:]:
            p = analiz.paylar(s)
            seyir.append({"id": s["id"], "ad": s["ad"], "tarih": s["tarih"], "z": round(sum(v["pay"] for d, v in p.items() if analiz.grup(d) == "zorlayıcı")),
                          "i": round(sum(v["pay"] for d, v in p.items() if analiz.grup(d) == "olumlu"))})
        y.append({"ad": ad, "sayi": len(hepsi), "analizli": len(x), "tarih": hepsi[-1]["tarih"], "son": hepsi[-1]["id"], "seyir": seyir,
                  "bekleyen": sum(s["id"] in ISLER for s in hepsi), "eksik": sum(not s["analizli"] and s["id"] not in ISLER for s in hepsi),
                  "dikkat": sum(bool(b.get("dikkat")) for b in x[-1]["bolumler"]) if x else 0,
                  "hazir": guncel, "sorulacak": [a["ne"] for a in h["adimlar"] if not a["sonuc"]][:3] if guncel else [],
                  "seanslar": [{"id": s["id"], "ad": s["ad"], "tarih": s["tarih"]} for s in reversed(hepsi)] if not ad else []})
    return sorted(y, key=lambda q: (not q["ad"], -q["tarih"]))


@app.get("/api/gelisim")
def gelisim(danisan: str):
    x = danisan_seanslari(danisan)
    tumu = tum_seanslar()
    y = yorumlar().get(danisan)
    return {"danisan": danisan, "seanslar": [{k: s[k] for k in ("id", "ad", "tarih", "sure")} | {"paylar": analiz.paylar(s), "donum": analiz.donum_noktalari(s["bolumler"]), "model": s.get("model"), "eski": s.get("surum", 1) < SURUM} for s in x],
            "yorum": y, "guncel": bool(y and x and y["imza"] == imza(x)),
            "bekleyen": sum(danisani(s) == danisan and s["id"] in ISLER for s in tumu),
            "eksik": sum(danisani(s) == danisan and not s["analizli"] and s["id"] not in ISLER for s in tumu)}


class Kim(BaseModel):
    danisan: str


def modelle(is_, model=yazici):
    try:
        return is_(model())
    except analiz.AnalizHatasi as h:
        raise HTTPException(503, str(h))


@app.post("/api/gelisim/yorum")
def gelisim_yorum(d: Kim):
    x = danisan_seanslari(d.danisan)
    if len(x) < 2:
        raise HTTPException(400, "Gelişim için aynı danışanın en az iki analiz edilmiş seansı gerekir.")
    with YORUM:
        y, im = yorumlar().get(d.danisan), imza(x)
        if y and y["imza"] == im:  # sırada beklerken hazırlanmış
            return y
        y = modelle(lambda m: analiz.gelisim_yorumla(m, x)) | {"imza": im}
        with YAZ:
            hepsi = yorumlar() | {d.danisan: y}
            dosya.yaz(VERI / "gelisim.json", hepsi)
    return y


@app.post("/api/gelisim/kisiler")
def gelisim_kisiler(d: Kim):
    """Yalnızca ilişki haritasını yeniden çıkarır."""
    x = danisan_seanslari(d.danisan)
    with YORUM:
        kisiler = modelle(lambda m: analiz.iliski_haritasi(m, x))
        if not kisiler:
            raise HTTPException(503, "Kişiler bulunamadı ya da model cevap vermedi. Biraz sonra yeniden dene.")
        with YAZ:
            hepsi = yorumlar()
            if d.danisan not in hepsi:
                raise HTTPException(409, "Önce genel gidiş hazırlanmalı.")
            hepsi[d.danisan]["kisiler"] = kisiler
            dosya.yaz(VERI / "gelisim.json", hepsi)
    return {"kisiler": kisiler}


@app.post("/api/gelisim/yeniden")
def gelisim_yeniden(d: Kim):
    for s in danisan_seanslari(d.danisan):
        try:
            baslat(s)
        except HTTPException:  # zaten sırada
            pass
    return {"tamam": True}


def hazirlik_verisi(danisan):
    x = danisan_seanslari(danisan)
    if not x:
        raise HTTPException(404, "Bu danışanın analiz edilmiş seansı yok.")
    son, h = x[-1], yorumlar("hazirlik").get(danisan)
    sesler.yorumla(son["bolumler"])
    dikkat = []
    for b in son["bolumler"]:
        neden = "risk işareti olabilir" if b.get("dikkat") else "söz ile ses uyuşmuyor olabilir" if b.get("uyusmaz") else None
        if neden:
            dikkat.append({"bas": b["bas"], "metin": b["metin"], "neden": neden})
    zor = sorted((b for b in son["bolumler"] if b.get("konusmaci") == "danisan" and b.get("duygu") and analiz.grup(b["duygu"]) == "zorlayıcı"), key=lambda b: -b["yogunluk"])
    dikkat += [{"bas": b["bas"], "metin": b["metin"], "neden": f"{b['duygu']} {b['yogunluk']}/10"} for b in zor if b["bas"] not in {q["bas"] for q in dikkat}][:3]
    o = son.get("ozet") or {}
    return {"danisan": danisan, "sonraki": len(x) + 1, "tarih": son["tarih"], "seans": son["id"], "ozet": o.get("ozet", ""), "sorular": o.get("sorular", []),
            "dikkat": sorted(dikkat, key=lambda q: q["bas"]), "not": son.get("not", ""), "adimlar": h["adimlar"] if h else [], "guncel": bool(h and h["imza"] == imza(x))}


@app.get("/api/hazirlik")
def hazirlik(danisan: str):
    return hazirlik_verisi(danisan)


@app.post("/api/hazirlik")
def hazirlik_yap(d: Kim):
    x = danisan_seanslari(d.danisan)
    if not x:
        raise HTTPException(404, "Bu danışanın analiz edilmiş seansı yok.")
    with HAZIRLIK:
        h, im = yorumlar("hazirlik").get(d.danisan), imza(x)
        if not h or h["imza"] != im:
            h = modelle(lambda m: analiz.hazirlik(m, x)) | {"imza": im}
            with YAZ:
                hepsi = yorumlar("hazirlik") | {d.danisan: h}
                dosya.yaz(VERI / "hazirlik.json", hepsi)
    return hazirlik_verisi(d.danisan)


@app.get("/api/hazirlik/rapor")
def hazirlik_rapor(danisan: str, tur: str = "word"):
    return belge(rapor.hazirlik_icerik(hazirlik_verisi(danisan)), tur, f"hazirlik-{time.strftime('%Y-%m-%d')}")


class Not(BaseModel):
    metin: str = Field("", max_length=20000)


@app.put("/api/seans/{sid}/not")
def not_yaz(sid: str, d: Not):
    """Psikoloğun kendi notu. Hiçbir modele gönderilmez."""
    with duzenle(sid, "Seans işlenirken not kaydedilemez.") as s:
        s["not"] = d.metin
    return {"tamam": True}


class Soru(BaseModel):
    soru: str = Field(min_length=2, max_length=500)
    seans: str = ""
    danisan: str = ""


@app.post("/api/soru")
def soru(d: Soru):
    x = [oku(d.seans)] if d.seans else danisan_seanslari(d.danisan)
    if not x or not x[0]["bolumler"]:
        raise HTTPException(400, "Soru sorulacak bir konuşma yok.")
    return modelle(lambda m: analiz.soru_sor(m, x, d.soru), lambda: analiz.Model(ayarlar()))


def belge(parcalar, tur, ad):
    if tur == "pdf":
        return HTMLResponse(rapor.sayfa(parcalar))
    return Response(rapor.word(parcalar), media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="{ad}.docx"'})


@app.get("/api/seans/{sid}/rapor")
def rapor_al(sid: str, tur: str = "word", metin: bool = False, dokum: bool = True, yalniz: bool = False):
    s = getir(sid)
    if not s["analizli"] or s["is"]:
        raise HTTPException(409, "Seans notu için analizin bitmesi gerekir.")
    gun = time.strftime("%Y-%m-%d", time.localtime(s["tarih"]))
    if yalniz:
        return belge(rapor.dokum_icerik(s), tur, f"konusma-dokumu-{gun}")
    return belge(rapor.icerik(s, s["isaretler"], s["sessizlikler"], metin, dokum), tur, f"seans-notu-{gun}")


@app.get("/api/gelisim/rapor")
def genel_rapor(danisan: str, tur: str = "word", dokum: bool = False):
    x = danisan_seanslari(danisan)
    if not x:
        raise HTTPException(404, "Bu danışanın analiz edilmiş seansı yok.")
    for s in x:
        s.setdefault("isaretler", ai_isaretleri(s))
    y = yorumlar().get(danisan)
    return belge(rapor.genel_icerik(danisan, x, y, bool(y and y["imza"] == imza(x)), dokum), tur, f"genel-rapor-{time.strftime('%Y-%m-%d')}")


class Isaret(BaseModel):
    not_: str = Field("", alias="not", max_length=300)


def isaret_yaz(sid, i, yeni_isaret):
    with duzenle(sid, "Analiz sürerken işaret değiştirilemez.") as s:
        if not 0 <= i < len(s["bolumler"]):
            raise HTTPException(404, "Bölüm yok.")
        kalan = [m for m in s.get("isaretler", ai_isaretleri(s)) if m["i"] != i]
        s["isaretler"] = kalan + ([yeni_isaret] if yeni_isaret else [])
    return {"isaretler": s["isaretler"]}


@app.put("/api/seans/{sid}/isaret/{i}")
def isaretle(sid: str, i: int, d: Isaret):
    return isaret_yaz(sid, i, {"i": i, "not": d.not_.strip(), "ai": False})


@app.delete("/api/seans/{sid}/isaret/{i}")
def isaret_kaldir(sid: str, i: int):
    return isaret_yaz(sid, i, None)


@app.delete("/api/seans/{sid}")
def sil(sid: str):
    with YAZ:
        ad = danisani(oku(sid))
        if sid in ISLER:
            raise HTTPException(409, "Seans işlenirken silinemez.")
        try:
            dosya.klasor_sil(klasor(sid))
        except PermissionError:
            raise HTTPException(409, "Seansın sesi şu anda başka bir yerde açık. Kapatıp yeniden dene.")
        yorum_sil(ad)  # silinen seanstan çıkarılmış özet de kalmasın
    return {"tamam": True}


# --- danışan simülatörü ---

SIM = threading.Lock()  # aynı görüşmeye iki cevap birden yazılmasın


def simler():
    return dosya.oku(VERI / "simulator.json", {})


def sim_oku(kid):
    s = simler().get(kid)
    if not s:
        raise HTTPException(404, "Görüşme bulunamadı.")
    return s


def sim_yaz(s):
    with YAZ:
        dosya.yaz(VERI / "simulator.json", simler() | {s["id"]: s})


def sim_modeli():
    m = yazici()
    (m.model if isinstance(m, analiz.Yedekli) else m).sicaklik = 0.45  # danışan her seferinde aynı konuşmasın
    return m


def sim_ver(s):
    """Danışanın duygusu ve sakladığı konu görüşme bitmeden gösterilmez."""
    if s.get("sonuc"):
        return s | {"turler": simulator.TURLER}
    return s | {"mesajlar": [{"kim": m["kim"], "metin": m["metin"]} for m in s["mesajlar"]]}


@app.get("/api/sim")
def sim_liste():
    hepsi = sorted(simler().values(), key=lambda s: -s["tarih"])
    return {"kisiler": [{"ad": k, "tanitim": v["tanitim"]} for k, v in simulator.KISILER.items()],
            "gecmis": [{k: s[k] for k in ("id", "kisi", "zorluk", "tarih")} | {"soz": sum(m["kim"] == "psikolog" for m in s["mesajlar"]), "bitti": bool(s.get("sonuc"))} for s in hepsi]}


class SimYeni(BaseModel):
    kisi: str
    zorluk: str = Field("acik", pattern="^(acik|kapali)$")


@app.post("/api/sim")
def sim_baslat(d: SimYeni):
    if d.kisi not in simulator.KISILER:
        raise HTTPException(400, "Böyle bir danışan yok.")
    s = {"id": uuid.uuid4().hex[:12], "kisi": d.kisi, "zorluk": d.zorluk, "tarih": time.time(), "sonuc": None,
         "mesajlar": [{"kim": "danisan", "metin": simulator.KISILER[d.kisi]["ilk"], "duygu": "nötr", "yogunluk": 0}]}
    sim_yaz(s)
    return sim_ver(s)


@app.get("/api/sim/{kid}")
def sim_getir(kid: str):
    return sim_ver(sim_oku(kid))


class SimSoz(BaseModel):
    metin: str = Field(min_length=1, max_length=1000)


@app.post("/api/sim/{kid}/soz")
def sim_soz(kid: str, d: SimSoz):
    metin = d.metin.strip()
    if not metin:
        raise HTTPException(400, "Boş söz gönderilemez.")
    with SIM:
        s = sim_oku(kid)
        if s.get("sonuc"):
            raise HTTPException(409, "Bu görüşme bitti.")
        if sum(m["kim"] == "psikolog" for m in s["mesajlar"]) >= simulator.EN_COK:
            raise HTTPException(409, f"Bir görüşme en çok {simulator.EN_COK} söz sürer. Görüşmeyi bitirip değerlendirmeyi gör.")
        y = modelle(lambda m: simulator.yanitla(m, s, metin), sim_modeli)
        s["mesajlar"] += [{"kim": "psikolog", "metin": metin}, y]
        sim_yaz(s)
    return sim_ver(s)


@app.post("/api/sim/{kid}/ipucu")
def sim_ipucu(kid: str):
    s = sim_oku(kid)
    if s.get("sonuc"):
        raise HTTPException(409, "Bu görüşme bitti.")
    y = modelle(lambda m: simulator.ipucu(m, s))
    with SIM:
        s = sim_oku(kid)
        s["ipucu"] = s.get("ipucu", 0) + 1
        sim_yaz(s)
    return {"oneriler": y}


@app.post("/api/sim/{kid}/bitir")
def sim_bitir(kid: str):
    with SIM:
        s = sim_oku(kid)
        if not s.get("sonuc"):
            if sum(m["kim"] == "psikolog" for m in s["mesajlar"]) < 3:
                raise HTTPException(400, "Değerlendirme için en az 3 söz söylemelisin.")
            s["sonuc"] = modelle(lambda m: simulator.degerlendir(m, s))
            sim_yaz(s)
    return sim_ver(s)


@app.delete("/api/sim/{kid}")
def sim_sil(kid: str):
    with SIM, YAZ:
        hepsi = simler()
        hepsi.pop(kid, None)
        dosya.yaz(VERI / "simulator.json", hepsi)
    return {"tamam": True}


# --- model yarışı ---

@app.get("/api/yaris")
def yaris_durum():
    return yaris.puanla() | {"secili": secimler()}


@app.get("/api/yaris/modeller")
def yaris_modeller():
    return yaris.modeller(ayarlar())


class Yarisanlar(BaseModel):
    modeller: list[str] = Field(min_length=1, max_length=12)


@app.post("/api/yaris/baslat")
def yaris_baslat(d: Yarisanlar):
    izinli = set(yaris.modeller(ayarlar())["liste"])
    adlar = [m for m in dict.fromkeys(d.modeller) if m in izinli]
    if not adlar:
        raise HTTPException(400, "Seçilen modeller listede yok. Sayfayı yenileyip tekrar dene.")
    if ISLER:
        raise HTTPException(409, "Bir seans analiz ediliyor. Bitince yarışı başlat.")
    if not yaris.baslat(ayarlar(), adlar):
        raise HTTPException(409, "Yarış zaten sürüyor.")
    return {"tamam": True}


@app.post("/api/yaris/durdur")
def yaris_durdur():
    yaris.DUR.set()
    return {"tamam": True}


class Secim(BaseModel):
    model: str
    is_: str = Field(alias="is", pattern="^(analiz|metin)$")


@app.post("/api/yaris/sec")
def yaris_sec(d: Secim):
    if d.model not in {x["ad"] for x in yaris.puanla()["tablo"] if not x["hata"]}:
        raise HTTPException(400, "Yalnızca yarışı tamamlamış bir model seçilebilir.")
    with YAZ:
        v = {k: m for k, m in secimler().items() if m} | {d.is_: d.model}
        v["model"] = v.get("metin") or d.model  # ikinci iş seçilmediyse aynı model kullanılır
        dosya.yaz(VERI / "model.json", v)
        KAPALI.pop(d.model, None)
    return {"tamam": True}


@app.get("/api/yaris/sozler")
def yaris_sozler(kisi: str):
    # Yazarın etiketi ve başkalarının cevapları bilerek gönderilmez.
    return {"sozler": [{k: s[k] for k in ("id", "kisi", "psikolog", "metin")} for s in yaris.SOZLER], "cevaplar": yaris.etiketler().get(kisi, {})}


class Etiket(BaseModel):
    kisi: str = Field(min_length=1, max_length=40)
    id: str
    duygu: str


@app.post("/api/yaris/etiket")
def yaris_etiket(d: Etiket):
    if d.duygu not in analiz.DUYGULAR or d.id not in {s["id"] for s in yaris.SOZLER} or not d.kisi.strip():
        raise HTTPException(400, "Geçersiz etiket.")
    return {"biten": yaris.etiketle(d.kisi.strip(), d.id, d.duygu)}


@app.delete("/api/yaris/etiket")
def yaris_etiket_sil(kisi: str):
    yaris.etiketci_sil(kisi)
    return {"tamam": True}


@app.get("/api/yaris/rapor")
def yaris_rapor(tur: str = "md"):
    if tur == "csv":
        return Response(yaris.csv(), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="model-yarisi-veri.csv"'})
    return Response(yaris.rapor(), media_type="text/markdown; charset=utf-8", headers={"Content-Disposition": 'attachment; filename="model-yarisi-rapor.md"'})
