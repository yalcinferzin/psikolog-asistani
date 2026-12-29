"""Seans notu: Word dosyası ve yazdırılabilir sayfa (PDF)."""
import io
import re
from datetime import datetime
from html import escape

from .analiz import DUYGULAR, donum_noktalari, grup, paylar

AYLAR = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
UYARI = "Bu not yapay zekâ tarafından hazırlanmış bir taslaktır, teşhis değildir. Psikolog tarafından kontrol edilmelidir."


def dk(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def tarih(z):
    t = datetime.fromtimestamp(z)
    return f"{t.day} {AYLAR[t.month - 1]} {t.year}"


def _sozler(b):
    """Aynı kişinin art arda sözlerini tek paragrafta toplar."""
    y, son = [], None
    for x in b:
        kim = {"danisan": "Danışan", "psikolog": "Psikolog"}.get(x.get("konusmaci"), "Konuşan")
        if son and son[1] == kim:
            son[2] += " " + x["metin"]
        else:
            son = [dk(x["bas"]), kim, x["metin"]]
            y.append(("soz", son))
    return y


def dokum_icerik(s):
    """Yalnızca konuşma: özet, duygu etiketi ya da yorum yok."""
    bilgi = ([f"Danışan: {s['danisan']}"] if s.get("danisan") else []) + [f"Tarih: {tarih(s['tarih'])}", f"Süre: {dk(s['sure'] or 0)}"]
    return [("baslik", s["ad"] + ", konuşma dökümü"), ("bilgi", "    ".join(bilgi)),
            ("bilgi", "Ses kaydı otomatik olarak yazıya çevrilmiştir, hatalı kelimeler olabilir.")] + _sozler(s["bolumler"])


def _not(s):
    metin = (s.get("not") or "").strip()
    return [("h", "Psikoloğun notu")] + [("p", x) for x in metin.splitlines() if x.strip()] if metin else []


DURUM = {"yapti": "Yaptı", "kismen": "Kısmen", "yapmadi": "Yapmadı"}


def hazirlik_icerik(h):
    y = [("baslik", f"{h['danisan']}, {h['sonraki']}. seansa hazırlık"), ("bilgi", f"Son görüşme: {tarih(h['tarih'])}"),
         ("h", "Sorulacaklar")]
    acik, biten = [a for a in h["adimlar"] if not a["sonuc"]], [a for a in h["adimlar"] if a["sonuc"]]
    y += [("madde", f"{a['ne']} ({a['kaynak']['seans_no']}. seansta: \"{a['kaynak']['metin']}\")") for a in acik] or [("p", "Sonucu konuşulmamış bir adım bulunamadı.")]
    if biten:
        y += [("h", "Sonucu konuşulanlar"), ("tablo", (["Ne yapacaktı", "Durum", "Sonuç"],
              [[f"{a['ne']} ({a['kaynak']['seans_no']}. seans)", DURUM[a["sonuc"]["durum"]], f"{a['sonuc']['ne']} ({a['sonuc']['kaynak']['seans_no']}. seans)"] for a in biten], [4, 1.4, 4.6]))]
    y += [("h", "Son seansın özeti"), ("p", h["ozet"] or "Özet yok.")]
    if h["dikkat"]:
        y += [("h", "Üzerinde durulabilecek anlar")] + [("madde", f"{dk(x['bas'])}, {x['neden']}: \"{x['metin']}\"") for x in h["dikkat"]]
    if h["sorular"]:
        y += [("h", "Sorulabilecek sorular")] + [("madde", q) for q in h["sorular"]]
    return y + _not(h) + [("dip", UYARI)]


def genel_icerik(danisan, seanslar, yorum, guncel, dokum):
    """Bir danışanın bütün seansları tek belgede."""
    n, P = len(seanslar), [paylar(s) for s in seanslar]
    y = [("baslik", f"{danisan}, genel rapor"),
         ("bilgi", f"{n} seans    {tarih(seanslar[0]['tarih'])} - {tarih(seanslar[-1]['tarih'])}"), ("h", "Genel gidiş")]
    if yorum:
        y.append(("p", yorum["ozet"]))
        if not guncel:
            y.append(("bilgi", "Bu yorum, seanslar son kez değiştirilmeden önce yazılmıştır. Gelişim ekranını açınca yenilenir."))
    else:
        y.append(("p", "Seansları karşılaştıran yorum henüz hazırlanmadı."))

    def pay(p, g):
        return sum(v["pay"] for k, v in p.items() if grup(k) == g)

    satirlar = []
    for i, (s, p) in enumerate(zip(seanslar, P), 1):
        z, o = round(pay(p, "zorlayıcı")), round(pay(p, "olumlu"))
        cok = max((k for k in p if k != "nötr"), key=lambda k: p[k]["pay"], default=None)
        satirlar.append([f"{i}. seans", tarih(s["tarih"]), f"%{z}", f"%{max(0, 100 - z - o)}", f"%{o}", f"{cok} (%{p[cok]['pay']:.0f})" if cok else "yok"])
    y += [("h", "Seanslara göre duygular"), ("bilgi", "Yüzdeler, danışanın konuşma süresindeki paydır."),
          ("tablo", (["Seans", "Tarih", "Zorlayıcı", "Nötr", "Olumlu", "En çok geçen duygu"], satirlar, [1.5, 2.4, 1.5, 1.2, 1.3, 2.6]))]
    var = [k for k in DUYGULAR if any(k in p for p in P)]

    def h(p, k):
        return f"%{p[k]['pay']:.0f}" if k in p else "-"
    if 2 <= n <= 6:
        y.append(("tablo", (["Duygu"] + [f"{i}. seans" for i in range(1, n + 1)], [[k] + [h(p, k) for p in P] for k in var], [1.6] + [1.2] * n)))
    elif n > 6:
        y.append(("tablo", (["Duygu", "İlk seans", "Son seans", "Bütün seansların ortalaması"],
                            [[k, h(P[0], k), h(P[-1], k), f"%{sum(p.get(k, {'pay': 0})['pay'] for p in P) / n:.0f}"] for k in var], [2, 2, 2, 3])))
    konular = [k for k in (yorum or {}).get("konular", []) if k.get("yerler")]
    if konular:
        y += [("h", "Konuşulan konular"), ("tablo", (["Konu", "Hangi seansta hangi duyguyla", "Son durum"],
              [[k["ad"], "; ".join(f"{q['seans_no']}. seans: {', '.join(q['duygular'])}" if q.get("duygular") else f"{q['seans_no']}. seans" for q in k.get("harita") or k["yerler"]), k["durum"]] for k in konular], [2.2, 4.2, 3.6]))]
    risk = [(i, b) for i, s in enumerate(seanslar, 1) for b in s["bolumler"] if b.get("dikkat")]
    if risk:
        y += [("h", "Psikoloğun bakması gereken sözler"), ("tablo", (["Seans", "An", "Söz"], [[str(i), dk(b["bas"]), b["metin"]] for i, b in risk], [1, 1, 8]))]
    for i, s in enumerate(seanslar, 1):
        o, b = s.get("ozet") or {}, s["bolumler"]
        y += [("h", f"{i}. seans, {tarih(s['tarih'])}"), ("p", o.get("ozet") or "Özet üretilemedi.")]
        if o.get("temalar"):
            y.append(("p", "Temalar: " + ", ".join(o["temalar"]) + "."))
        for m in sorted(s.get("isaretler", []), key=lambda m: m["i"]):
            soz = b[m["i"]]["metin"]
            y.append(("madde", f"{dk(b[m['i']]['bas'])}: \"{soz[:140]}{'…' if len(soz) > 140 else ''}\"" + (f" {m['not']}" if m["not"] else "")))
        if (s.get("not") or "").strip():
            y.append(("p", "Psikoloğun notu: " + " ".join(s["not"].split())))
    son = (seanslar[-1].get("ozet") or {}).get("sorular")
    if son:
        y += [("h", "Sonraki seans için sorular")] + [("madde", q) for q in son]
    y.append(("dip", UYARI))
    if dokum:
        for i, s in enumerate(seanslar, 1):
            y += [("h", f"{i}. seansın konuşma dökümü")] + _sozler(s["bolumler"])
    return y


def icerik(s, isaretler, sessizlikler, metin, dokum):
    """(tür, veri) sırası: iki çıktı da aynı içeriği kullanır."""
    b = s["bolumler"]
    o = s.get("ozet") or {}
    bilgi = [f"Tarih: {tarih(s['tarih'])}", f"Süre: {dk(s['sure'] or 0)}"]
    if s.get("danisan"):
        bilgi.insert(0, f"Danışan: {s['danisan']}")
    y = [("baslik", s["ad"]), ("bilgi", "    ".join(bilgi)), ("h", "Özet"), ("p", o.get("ozet") or "Özet üretilemedi.")]
    if o.get("temalar"):
        y.append(("p", "Temalar: " + ", ".join(o["temalar"]) + "."))
    risk = [x for x in b if x.get("dikkat")]
    if risk:
        y += [("h", "Psikoloğun bakması gereken sözler"), ("tablo", (["An", "Söz"], [[dk(x["bas"]), x["metin"]] for x in risk], [1, 9]))]
    if isaretler:
        y += [("h", "Önemli anlar"), ("tablo", (["An", "Söz", "Not"],
              [[dk(b[m["i"]]["bas"]), b[m["i"]]["metin"], m["not"]] for m in sorted(isaretler, key=lambda m: m["i"])], [1, 5, 4]))]
    y += _not(s)
    donum = donum_noktalari(b)
    if donum:
        y += [("h", "Dönüm noktaları"), ("bilgi", "Duygunun yön değiştirdiği anlar. Önceki söz, değişimin nedeni olmayabilir."),
              ("tablo", (["An", "Değişim", "Hemen öncesinde psikolog", "Danışanın sözü"], [[dk(q["an"]), f"{q['once']}, sonra {q['sonra']}", q["psikolog"] or "Danışan kendi anlatırken", q["soz"]] for q in donum], [1, 2.2, 3.4, 3.4]))]
    p = sorted(paylar(s).items(), key=lambda x: -x[1]["pay"])
    y += [("h", "Duygular"), ("tablo", (["Duygu", "Konuşma süresindeki payı", "Ortalama yoğunluk"],
          [[d, f"%{v['pay']:.0f}", "" if d == "nötr" else f"{v['yogunluk']:.0f}/10"] for d, v in p], [4, 3, 3]))]
    sesli = [x for x in sessizlikler if b[x["i"]].get("konusmaci") == "danisan"]
    uyusmaz = [x for x in b if x.get("uyusmaz")]
    if sesli or uyusmaz:
        y.append(("h", "Ses ve sessizlik"))
        y += [("madde", f"{dk(x['bas'])}: {int(x['sure'] + 0.5)} saniye sessizlik, ardından \"{b[x['i']]['metin'][:90]}{'…' if len(b[x['i']]['metin']) > 90 else ''}\"") for x in sesli]
        y += [("madde", f"{dk(x['bas'])}: Söz ile ses uyuşmuyor olabilir ({', '.join(x['rozet'])}).") for x in uyusmaz]
    if o.get("sorular"):
        y.append(("h", "Sonraki seans için sorular"))
        y += [("madde", q) for q in o["sorular"]]
    if metin:
        y += [("h", "Duygu etiketli konuşma"), ("tablo", (["An", "Konuşan", "Söz", "Duygu"], [[dk(x["bas"]), {"danisan": "Danışan", "psikolog": "Psikolog"}.get(x.get("konusmaci"), ""), x["metin"],
              f"{x['duygu']} {x['yogunluk']}/10" if x.get("konusmaci") == "danisan" and x.get("duygu") not in (None, "nötr") else ""] for x in b], [1, 1.6, 5.6, 1.8]))]
    y.append(("dip", UYARI))
    if dokum:
        y += [("h", "Konuşma dökümü"), ("bilgi", "Ses kaydının yazıya çevrilmiş hâlidir. Duygu etiketi ya da yorum içermez.")]
        y += _sozler(b)
    return y


def _temiz(x):
    """Başka programdan yapıştırılan notlardaki görünmez karakterler Word dosyasını bozar."""
    if isinstance(x, str):
        return re.sub(r"[\x00-\x08\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", re.sub(r"[\x0b\x0c]", " ", x))
    return type(x)(_temiz(q) for q in x) if isinstance(x, (list, tuple)) else x


def word(parcalar):
    parcalar = _temiz(parcalar)
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    d = Document()
    d.core_properties.title = parcalar[0][1][:255]
    d.core_properties.author = ""
    bol = d.sections[0]
    bol.page_width, bol.page_height = Cm(21), Cm(29.7)
    bol.left_margin = bol.right_margin = bol.top_margin = bol.bottom_margin = Cm(2.2)
    koyu = RGBColor(0x21, 0x2C, 0x66)
    for ad, boy, once, sonra in (("Normal", 11, 0, 6), ("Title", 22, 0, 4), ("Heading 1", 14, 16, 6), ("List Bullet", 11, 0, 3)):
        st = d.styles[ad]
        st.font.name, st.font.size = "Calibri", Pt(boy)
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for k in list(rf.attrib):
            if "Theme" in k:
                del rf.attrib[k]
        for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(k), "Calibri")
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(once), Pt(sonra)
        if ad in ("Title", "Heading 1"):
            st.font.color.rgb, st.font.bold, st.paragraph_format.keep_with_next = koyu, True, True
    cizgi = d.styles["Title"].element.pPr.find(qn("w:pBdr"))
    if cizgi is not None:
        d.styles["Title"].element.pPr.remove(cizgi)
    for tur, v in parcalar:
        if tur == "baslik":
            d.add_paragraph(v, "Title")
        elif tur == "h":
            d.add_paragraph(v, "Heading 1")
        elif tur == "madde":
            d.add_paragraph(v, "List Bullet")
        elif tur == "soz":
            p = d.add_paragraph()
            r = p.add_run(f"{v[0]}  ")
            r.font.color.rgb, r.font.size = RGBColor(0x59, 0x62, 0x8A), Pt(10)
            p.add_run(f"{v[1]}: ").bold = True
            p.add_run(v[2])
        elif tur in ("p", "bilgi", "dip"):
            r = d.add_paragraph().add_run(v)
            if tur != "p":
                r.font.color.rgb, r.font.size = RGBColor(0x59, 0x62, 0x8A), Pt(10)
        else:
            basliklar, satirlar, oran = v
            t = d.add_table(rows=1, cols=len(basliklar), style="Table Grid")
            t.alignment, t.autofit = WD_TABLE_ALIGNMENT.LEFT, False
            en = [Cm(16.6 * o / sum(oran)) for o in oran]
            for satir in satirlar:
                t.add_row()
            for ri, satir in enumerate([basliklar] + satirlar):
                trpr = t.rows[ri]._tr.get_or_add_trPr()
                trpr.append(OxmlElement("w:cantSplit"))
                if ri == 0:
                    trpr.append(OxmlElement("w:tblHeader"))
                for ci, x in enumerate(satir):
                    h = t.cell(ri, ci)
                    h.width = en[ci]
                    h.paragraphs[0].paragraph_format.space_after = Pt(2)
                    r = h.paragraphs[0].add_run(x)
                    r.font.size, r.font.bold = Pt(10), ri == 0
                    if ri == 0:
                        g = OxmlElement("w:shd")
                        for k, w in (("val", "clear"), ("color", "auto"), ("fill", "E9EDF6")):
                            g.set(qn("w:" + k), w)
                        h._tc.get_or_add_tcPr().append(g)
            for ci, w in enumerate(en):
                t.columns[ci].width = w
            d.add_paragraph().paragraph_format.space_after = Pt(0)
    cikti = io.BytesIO()
    d.save(cikti)
    return cikti.getvalue()


def sayfa(parcalar):
    parcalar = _temiz(parcalar)
    y, liste = [], False
    for tur, v in parcalar:
        if liste and tur != "madde":
            y.append("</ul>")
            liste = False
        if tur == "madde":
            if not liste:
                y.append("<ul>")
                liste = True
            y.append(f"<li>{escape(v)}</li>")
        elif tur == "soz":
            y.append(f'<p class="soz"><span>{escape(v[0])}</span> <b>{escape(v[1])}:</b> {escape(v[2])}</p>')
        elif tur == "tablo":
            b, s, oran = v
            y.append("<table><colgroup>" + "".join(f'<col style="width:{100 * o / sum(oran):.0f}%">' for o in oran) + "</colgroup><thead><tr>"
                     + "".join(f"<th>{escape(x)}</th>" for x in b) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{escape(x)}</td>" for x in r) + "</tr>" for r in s) + "</tbody></table>")
        else:
            e = {"baslik": "h1", "h": "h2"}.get(tur, "p")
            y.append(f'<{e} class="{tur}">{escape(v)}</{e}>')
    return f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>{escape(parcalar[0][1])}</title><style>
@page{{size:A4;margin:20mm}}body{{font:11pt/1.5 "Segoe UI",sans-serif;color:#1a2148;max-width:170mm;margin:24px auto;padding:0 16px}}
h1{{font-size:21pt;margin:0 0 4px}}h2{{font-size:13.5pt;margin:20px 0 6px;break-after:avoid}}p{{margin:0 0 8px}}.bilgi,.dip{{color:#59628a;font-size:10pt;white-space:pre-wrap}}.dip{{margin-top:24px}}.soz span{{color:#59628a;font-size:10pt;margin-right:4px}}
table{{border-collapse:collapse;width:100%;font-size:10pt;table-layout:fixed}}th,td{{border-bottom:1px solid #cdd4e8;text-align:left;vertical-align:top;padding:5px 8px 5px 0;overflow-wrap:anywhere}}tr{{break-inside:avoid}}ul{{margin:0;padding-left:20px}}
@media print{{body{{margin:0;padding:0;max-width:none}}}}</style></head><body>{"".join(y)}<script>addEventListener("load",()=>setTimeout(print,300))</script></body></html>"""
