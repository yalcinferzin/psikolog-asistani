"""Yapay seans: diyalog, bilinen duygu etiketleri ve seslendirme."""
import asyncio
import tempfile
import wave
from pathlib import Path

SESLER = {"psikolog": "tr-TR-AhmetNeural", "danisan": "tr-TR-EmelNeural"}
HZ = 24000

# (konuşmacı, metin, duygu). Kişiler ve olaylar tamamen uydurmadır.
DIYALOG = [
    ("psikolog", "Merhaba Elif, hoş geldin. Geçen haftadan bu yana nasıl geçti günlerin?", None),
    ("danisan", "Merhaba. Normal geçti aslında. Derslere gittim, akşamları kütüphanedeydim, hafta sonu da çamaşır, market derken bitti.", "nötr"),
    ("psikolog", "Sınav haftan yaklaşıyordu diye hatırlıyorum. O taraf nasıl gidiyor?", None),
    ("danisan", "İşte orası kötü. Sınav aklıma gelince kalbim hızlanıyor, ellerim terliyor. Ya hiçbir şey hatırlayamazsam diye düşünüp duruyorum.", "kaygı"),
    ("psikolog", "Bu düşünce en çok ne zaman geliyor?", None),
    ("danisan", "Gece yatınca. Saat üçe kadar tavana bakıyorum. Sabah kalkamayacağım, sınava geç kalacağım diye korkuyorum, korktukça da hiç uyuyamıyorum.", "kaygı"),
    ("psikolog", "Uykusuz kaldığın o gecelerde kendine neler söylüyorsun?", None),
    ("danisan", "Herkes yapıyor, bir tek sen yapamıyorsun diyorum. Sınıfta soru sorulunca yüzüm kızarıyor, yerin dibine girmek istiyorum. Herkes ne kadar yetersiz olduğumu görüyor gibi geliyor.", "utanç"),
    ("psikolog", "Bu yetersizlik hissini daha önce başka bir yerde yaşadığın oldu mu?", None),
    ("danisan", "Evde. Babam notlarımı hep ablamla karşılaştırırdı. Buna hâlâ çok sinirleniyorum. Bir kere bile aferin demedi, bu haksızlık! Düşündükçe bağırasım geliyor.", "öfke"),
    ("psikolog", "Öfkeni duyuyorum. Bunu babana hiç söyleyebildin mi?", None),
    ("danisan", "Geçen ay telefonda patladım, ağır konuştum. Sonra sesi titredi. Onu öyle kırdığım için kendimi affedemiyorum, keşke söylemeseydim, benim suçum.", "suçluluk"),
    ("psikolog", "O konuşmadan sonra aranız nasıl?", None),
    ("danisan", "Pek konuşmuyoruz. Eskiden pazar günleri birlikte kahvaltı ederdik. Şimdi o günleri düşününce içim acıyor, geçen pazar oturup ağladım.", "üzüntü"),
    ("psikolog", "Bunları paylaşabildiğin biri var mı çevrende?", None),
    ("danisan", "Yok ki. Yurtta herkesin grubu var, ben yemeğimi tek başıma yiyorum. Kalabalığın ortasında bile kimsem yokmuş gibi hissediyorum.", "yalnızlık"),
    ("psikolog", "Bunu burada söylemen kolay olmamıştır. Geçen hafta konuştuğumuz nefes egzersizini deneme fırsatın oldu mu?", None),
    ("danisan", "Denedim. İlk iki gece olmadı ama üçüncü gece omuzlarımın gevşediğini fark ettim. Üstümden bir yük kalkmış gibiydi, o gece rahat uyudum.", "rahatlama"),
    ("psikolog", "Bunu fark etmen çok kıymetli. Başka iyi gelen bir şey oldu mu?", None),
    ("danisan", "Evet! Perşembe günü staj yaptığım sınıfta bir öğrenci gelip konuyu sayenizde anladım dedi. O kadar sevindim ki bütün gün gülümsedim, çok mutlu oldum.", "mutluluk"),
    ("psikolog", "O an kendini yetersiz hissediyor muydun?", None),
    ("danisan", "Hayır, hiç aklıma gelmedi. Belki de o kadar yetersiz değilimdir. Böyle devam edersem bu dönemi atlatabileceğime inanmaya başladım.", "umut"),
    ("psikolog", "Peki babanla ilgili bir adım atmak ister misin?", None),
    ("danisan", "Bu pazar arayıp kahvaltıya gelebilir miyim diye soracağım. Aramızın düzeleceğine dair içimde bir umut var.", "umut"),
    ("psikolog", "Güzel bir adım. Haftaya bu konuşmanın nasıl geçtiğine birlikte bakalım mı?", None),
    ("danisan", "Olur. Haftaya aynı saatte gelirim, salı saat ikide.", "nötr"),
]


P, D = "psikolog", "danisan"
# Dördüncü alan sesin nasıl olduğunu söyler: ara = sözden önceki sessizlik (sn), hiz = yüzde, ses = desibel.
HAFTALAR = {1: DIYALOG, 2: [
    (P, "Hoş geldin Elif. Bugün nasılsın?", None),
    (D, "İyiyim. Bir şey yok, her şey yolunda.", "nötr", {"ara": 4.5, "hiz": -25, "ses": -7}),
    (P, "Biraz bekledin cevap vermeden önce. Babanı arayacaktın, o konuşma nasıl geçti?", None),
    (D, "Aradım ama açmadı. Bütün pazar telefona baktım. Beni hâlâ affetmedi herhalde, içim çok acıdı, akşam yine ağladım.", "üzüntü", {"ara": 3.2, "hiz": -20, "ses": -5}),
    (P, "Zor bir gün olmuş. O akşam yanında biri var mıydı?", None),
    (D, "Hayır, odada tek başımaydım. Kime yazsam diye rehbere baktım, yazacak kimse bulamadım.", "yalnızlık", {"hiz": -15, "ses": -5}),
    (P, "Sınavların başladı mı?", None),
    (D, "İlki çarşamba günüydü. Kâğıdı görünce ellerim titredi, nefesim daraldı, bayılacağım diye çok korktum. Cuma günkünü düşününce hâlâ midem bulanıyor.", "kaygı", {"hiz": 22, "ses": 2}),
    (P, "O an ne yaptın?", None),
    (D, "Nefes egzersizini yaptım. Üç dakika sonra ellerim durdu, biraz gevşedim ve soruları okuyabildim.", "rahatlama"),
    (P, "Demek ki o anda kendine yardım edebilmişsin.", None),
    (D, "Öyle ama yanımdaki kız titrediğimi gördü. Çok utandım, sınavdan sonra kimseye bakmadan çıktım.", "utanç", {"ses": -4}),
    (P, "Bu hafta uykun nasıldı?", None),
    (D, "Kötü. Yatağa girince yine cuma günkü sınavı düşünüyorum, ya kalırsam diye korkuyorum, kalbim çarpıyor.", "kaygı", {"hiz": 18}),
    (P, "Gelecek hafta uyku öncesi için küçük bir plan yapalım. Uygun mu?", None),
    (D, "Olur, deneyelim.", "nötr"),
], 3: [
    (P, "Merhaba Elif. Uyku planını deneyebildin mi?", None),
    (D, "Denedim. Telefonu on birde bıraktım, nefes yaptım. Haftada dört gece rahat uyudum, sabah dinlenmiş kalktım.", "rahatlama"),
    (P, "Dört gece az değil. Sınavlar nasıl geçti?", None),
    (D, "İkisini geçtim! Notu görünce koridorda zıpladım, uzun zamandır bu kadar sevinmemiştim.", "mutluluk", {"hiz": 15, "ses": 4}),
    (P, "Bu sevinci kiminle paylaştın?", None),
    (D, "Babamı aradım, bu sefer açtı. Ama ilk sorduğu ablamın terfisini duydun mu oldu. Çok sinirlendim, yine mi ya, bir kere de beni sor!", "öfke", {"hiz": 20, "ses": 6}),
    (P, "O sinirle ne yaptın?", None),
    (D, "Bağırmadım. Ama telefonu çabuk kapattım, sonra da soğuk davrandım diye kendimi suçladım, bütün akşam içim içimi yedi.", "suçluluk", {"ara": 2.8, "hiz": -10, "ses": -4}),
    (P, "Bağırmamış olman geçen aya göre bir fark. Bunu nasıl görüyorsun?", None),
    (D, "Evet, belki de değişiyorum. Bir dahaki sefere ona ne hissettiğimi sakince söyleyebileceğime inanıyorum.", "umut"),
    (P, "Son sınavın ne zaman?", None),
    (D, "Pazartesi. Biraz gerginim, aklıma geldikçe endişeleniyorum ama eskisi gibi değil.", "kaygı"),
    (P, "Yurtta durum nasıl?", None),
    (D, "Yemekleri hâlâ yalnız yiyorum. Bazen kendimi görünmez gibi hissediyorum.", "yalnızlık", {"ara": 3.0, "hiz": -15, "ses": -5}),
], 4: [
    (P, "Hoş geldin. Bu hafta neler oldu?", None),
    (D, "Yan odadaki kız beni film gecesine çağırdı. Gittim, çok güldük. Gece odama dönerken yüzümde kocaman bir gülümseme vardı.", "mutluluk", {"hiz": 12, "ses": 3}),
    (P, "Gitmeye nasıl karar verdin?", None),
    (D, "Önce ya beni sıkıcı bulurlarsa diye endişelendim, kapıda beş dakika bekledim. Sonra girdim.", "kaygı"),
    (P, "Peki babanla konuşabildin mi?", None),
    (D, "Konuştum. Ablamla kıyaslayınca kendimi değersiz hissettiğimi söyledim. Uzun süre sustu, sonra farkında değildim dedi. Omuzlarımdan bir yük kalktı.", "rahatlama", {"ara": 2.6}),
    (P, "Bunu söylemek cesaret ister. Sonrasında ne hissettin?", None),
    (D, "Biraz da üzüldüm aslında. Bunca yıl konuşamamışız, o kaybettiğimiz zamana içim yandı.", "üzüntü", {"ara": 3.4, "hiz": -18, "ses": -5}),
    (P, "İkisi bir arada olabilir.", None),
    (D, "Evet. Ama pazar kahvaltısına çağırdı beni. Aramızın düzeleceğine artık gerçekten inanıyorum.", "umut"),
    (P, "Sınav sonuçların açıklandı mı?", None),
    (D, "Hepsi açıklandı, dönemi geçtim. Şimdi bahar dönemi için ders seçiyorum, perşembe kayıt var.", "nötr"),
], 5: [
    (P, "Merhaba Elif. Kahvaltı nasıldı?", None),
    (D, "Çok güzeldi. Babam benim sevdiğim böreği yapmış. Bana aferin kızım dedi, o kadar mutlu oldum ki gözlerim doldu.", "mutluluk", {"ses": 2}),
    (P, "Bunu uzun zamandır bekliyordun.", None),
    (D, "Evet. Her şey bir günde düzelmeyecek biliyorum ama ilk defa önümüzün açık olduğunu hissediyorum.", "umut"),
    (P, "İlk geldiğin haftayı hatırlıyor musun? O günden bugüne ne değişti?", None),
    (D, "Geceleri tavana bakmıyorum artık. Yatınca bedenim gevşiyor, içim huzurlu, rahatça uyuyorum.", "rahatlama", {"ara": 2.7}),
    (P, "Zorlanmaya devam ettiğin bir şey var mı?", None),
    (D, "Bahar döneminde staj sınıfında tek başıma ders anlatacağım. Onu düşününce hâlâ biraz kaygılanıyorum, avuçlarım terliyor.", "kaygı", {"hiz": 12}),
    (P, "O kaygı geldiğinde ne yapacağını biliyor musun?", None),
    (D, "Biliyorum. Nefes alacağım, bir de film gecesindeki arkadaşlarla prova yapacağız. Bu sefer başarabileceğime inanıyorum.", "umut"),
    (P, "Görüşmeleri iki haftada bire çıkarmak sana nasıl gelir?", None),
    (D, "Bence olur. Ayın ilk ve üçüncü salısı bana uyuyor.", "nötr"),
]}


from .ornek_kisiler import KEREM, NERMIN  # noqa: E402

KISILER = {
    "Elif": {"haftalar": HAFTALAR, "tanitim": "Öğrenci, sınav kaygısı ve babasıyla ilişkisi"},
    # Türkçede iki ses var: danışan erkekse psikolog kadın sesiyle konuşur.
    "Kerem": {"haftalar": KEREM, "tanitim": "Yazılımcı, iş yükü ve kontrolü bırakamamak",
              "ses": {"psikolog": "tr-TR-EmelNeural", "danisan": "tr-TR-AhmetNeural"}},
    "Nermin": {"haftalar": NERMIN, "tanitim": "Emekli, eşini kaybetmiş, yalnızlık", "ton": {"danisan": "-18Hz"}, "hiz": {"danisan": -8}},
}


async def _seslendir(yollar, diyalog=DIYALOG, kisi="Elif"):
    k = KISILER[kisi]
    import edge_tts
    for (kim, metin, _, *ek), yol in zip(diyalog, yollar):
        hiz = (ek[0].get("hiz", 0) if ek else 0) + k.get("hiz", {}).get(kim, 0)
        for deneme in range(3):
            try:
                await edge_tts.Communicate(metin, k.get("ses", SESLER)[kim], rate=f"{hiz:+d}%", pitch=k.get("ton", {}).get(kim, "+0Hz")).save(str(yol))
                break
            except Exception:
                if deneme == 2:
                    raise
                await asyncio.sleep(1.5 * (deneme + 1))


def uret(hedef: Path, hafta=1, kisi="Elif"):
    """hedef'e WAV yazar, her repliğin gerçek zamanını ve duygusunu döndürür."""
    import numpy as np
    from faster_whisper.audio import decode_audio
    diyalog = KISILER[kisi]["haftalar"][hafta]
    with tempfile.TemporaryDirectory() as gecici:
        yollar = [Path(gecici) / f"{i}.mp3" for i in range(len(diyalog))]
        asyncio.run(_seslendir(yollar, diyalog, kisi))
        parcalar, gercek, an = [], [], 0
        for (kim, metin, duygu, *ek), yol in zip(diyalog, yollar):
            ek = ek[0] if ek else {}
            ses = decode_audio(str(yol), sampling_rate=HZ)
            dolu = np.flatnonzero(np.abs(ses) > 0.01)  # hizmetin eklediği baş ve son boşluğu at
            if len(dolu):
                ses = ses[max(0, dolu[0] - 1200):dolu[-1] + 2400]
            ses = ses * 0.6 * 10 ** (ek.get("ses", 0) / 20)
            ara = np.zeros(int(HZ * ek.get("ara", 0.9)), dtype=np.float32)
            parcalar.append(ara)
            an += len(ara)
            gercek.append({"bas": round(an / HZ, 2), "bit": round((an + len(ses)) / HZ, 2),
                           "konusmaci": kim, "metin": metin, "duygu": duygu})
            parcalar.append(ses)
            an += len(ses)
    pcm = (np.clip(np.concatenate(parcalar), -1, 1) * 32767).astype("<i2")
    gecici = hedef.with_name("yarim-" + hedef.name)
    with wave.open(str(gecici), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(HZ)
        w.writeframes(pcm.tobytes())
    gecici.replace(hedef)  # yarıda kesilen dosya sağlam sanılmasın
    return gercek
