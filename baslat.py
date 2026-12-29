import logging
import socket
import threading
import time
import webbrowser

ADRES, KAPI = "http://127.0.0.1:8420", 8420


def acik_mi():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", KAPI)) == 0


def tarayici():
    """Uygulama hazır olunca sayfayı açar: erken açılan sayfa hata verir."""
    for _ in range(240):
        if acik_mi():
            break
        time.sleep(0.5)
    webbrowser.open(ADRES)


if __name__ == "__main__":
    if acik_mi():
        print("\nUygulama zaten acik, baska bir siyah pencerede calisiyor.")
        print("Guncelleme kurduysan once o pencereyi kapat, sonra baslat'i yeniden ac.\n")
        webbrowser.open(ADRES)
    else:
        import uvicorn
        # Tarayıcı bir ses bağlantısını erken kapatınca Windows'ta çıkan zararsız yazılar gizlenir.
        logging.getLogger("asyncio").addFilter(lambda k: not (k.exc_info and isinstance(k.exc_info[1], ConnectionError)))
        threading.Thread(target=tarayici, daemon=True).start()
        print(f"\nPsikolog Asistani aciliyor: {ADRES}\nKapatmak icin bu pencereyi kapat.\n")
        from uygulama import sunucu
        threading.Thread(target=sunucu.onar, daemon=True).start()
        uvicorn.run(sunucu.app, host="127.0.0.1", port=KAPI, log_level="warning")
