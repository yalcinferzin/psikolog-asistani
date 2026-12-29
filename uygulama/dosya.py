"""Dosya okuma ve yazma. Windows, o anda okunan bir dosyanın değiştirilmesine izin vermez; kısa süre beklenip yeniden denenir."""
import json
import time


def _dene(f, kez=40):
    for n in range(kez):
        try:
            return f()
        except PermissionError:
            if n == kez - 1:
                raise
            time.sleep(0.05)


def oku(yol, yoksa=None):
    if yoksa is not None and not yol.exists():
        return yoksa
    return json.loads(_dene(lambda: yol.read_text("utf-8")))


def yaz(yol, veri, girinti=None):
    """Önce yan dosyaya yazar: yarıda kesilirse eski dosya sağlam kalır."""
    gecici = yol.with_name(yol.name + ".tmp")
    gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=girinti), "utf-8")
    _dene(lambda: gecici.replace(yol))


def klasor_sil(yol):
    """Ya tamamen siler ya da hiç dokunmaz: dosyası açık olan klasörün adı değişmez."""
    hedef = yol.with_name("silinen-" + yol.name)
    _dene(lambda: yol.rename(hedef))
    (hedef / "seans.json").unlink(missing_ok=True)
    import shutil
    shutil.rmtree(hedef, ignore_errors=True)
