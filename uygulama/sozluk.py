"""Türkçe yazım sözlüğü: modelin uydurduğu kelimeleri ("boundum", "farketmiyor") bulur. Sözlük: hunspell-tr, Harun Reşit Zafer, MIT."""
import gzip
import re
import threading
from pathlib import Path

_KILIT = threading.Lock()
_VERI = None
_KUCUK = str.maketrans("Iİ", "ıi")


def kucult(x):
    return x.translate(_KUCUK).lower()


def _yukle():
    global _VERI
    with _KILIT:
        if _VERI is None:
            ekler, kokler = {}, {}
            with gzip.open(Path(__file__).with_name("sozluk_tr.txt.gz"), "rt", encoding="utf-8") as f:
                for satir in f:
                    if satir == "\n":
                        break
                    ek, sil, kosul, devam, bayrak = satir.rstrip("\n").split("\t")
                    kosul = None if kosul == "." else re.compile(kosul + "$")
                    ekler.setdefault(ek, []).append((sil, kosul, frozenset(devam.split(",")) if devam else frozenset(), frozenset(bayrak.split(","))))
                for satir in f:
                    kok, _, b = satir.rstrip("\n").partition("/")
                    kokler[kok] = f"{kokler[kok]},{b}" if kokler.get(kok) and b else b or kokler.get(kok, "")
            _VERI = ekler, kokler, max(map(len, ekler))
    return _VERI


def _coz(x, gereken, kat):
    """x sözlükte mi ya da bir kökten ek alarak kurulabiliyor mu? gereken: kökün taşıması gereken ek türleri."""
    ekler, kokler, uzun = _yukle()
    b = kokler.get(x)
    if b is not None and (gereken is None or gereken & set(b.split(","))):
        return True
    if kat == 2:
        return False
    for n in range(0, min(uzun, len(x) - 1) + 1):
        for sil, kosul, devam, bayrak in ekler.get(x[len(x) - n:] if n else "", ()):
            if gereken is not None and not gereken & devam:
                continue
            kok = x[:len(x) - n] + sil
            if (kosul is None or kosul.search(kok)) and _coz(kok, bayrak, kat + 1):
                return True
    return False


def dogru_mu(kelime):
    k = kucult(kelime)
    return any(_coz(x, None, 0) for x in {kelime, k, k.replace("â", "a").replace("î", "i").replace("û", "u")})


def supheliler(metin, bilinen=()):
    """Metindeki, sözlükte bulunmayan küçük harfli kelimeler. Özel adlar ve bilinen kelimeler sayılmaz."""
    bilinen = {kucult(k) for k in bilinen}
    y = []
    try:
        for m in re.finditer(r"[^\W\d_]+(?:['’][^\W\d_]+)?", metin):
            k = m.group()
            basta = not re.search(r"[^\s\"“”'‘’(]\s*[\"“‘'(]*$", metin[:m.start()]) or re.search(r"[.!?…:]\s*[\"“‘'(]*$", metin[:m.start()])
            if len(k) < 3 or "'" in k or "’" in k or k in y or kucult(k) in bilinen or (k[0].isupper() and not basta):
                continue
            if not dogru_mu(k):
                y.append(k)
    except (OSError, ValueError):  # sözlük dosyası yoksa ya da bozuksa denetim atlanır
        return []
    return y
