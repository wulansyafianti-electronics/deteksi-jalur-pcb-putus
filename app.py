"""
PCB Atelier — Deteksi Jalur PCB Putus dengan Segmentasi Citra
Dataset: DeepPCB (https://github.com/tangsanli5201/DeepPCB)
Alur: pilih/unggah citra -> resize/normalisasi -> filtering/segmentasi -> ekstraksi fitur
      -> klasifikasi (RF / SVM) -> visualisasi & ekspor laporan
Prototipe indikatif, bukan sertifikasi alat.
"""
import streamlit as st, numpy as np, pandas as pd, cv2, joblib, os, io, base64, datetime, math
import matplotlib
import os
import joblib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from collections import Counter
from skimage.feature import hog

st.set_page_config(page_title="PCB Atelier · Deteksi Jalur Putus", page_icon="🌸", layout="wide")

# =====================================================  KONSTANTA  =====================================================
NAMA = {1: 'open', 2: 'short', 3: 'mousebite', 4: 'spur', 5: 'copper', 6: 'pin-hole'}
URUT = [NAMA[i] for i in range(1, 7)]
LABEL_ID = {'open': 'Jalur putus', 'short': 'Hubung singkat', 'mousebite': 'Gigitan tikus',
            'spur': 'Taji', 'copper': 'Tembaga liar', 'pin-hole': 'Lubang jarum'}
INFO = {
    'open': 'Jalur tembaga terputus, arus tidak bisa lewat.',
    'short': 'Dua jalur yang seharusnya terpisah saling tersambung.',
    'mousebite': 'Gigitan kecil di tepi jalur, jalur jadi menyempit.',
    'spur': 'Tonjolan runcing menempel di sisi jalur.',
    'copper': 'Sisa tembaga liar di area yang seharusnya kosong.',
    'pin-hole': 'Lubang kecil di dalam jalur tembaga.',
}
# warna kotak (RGB) — palet sage & rose
WARNA = {'open': (201, 70, 105), 'short': (95, 107, 51), 'mousebite': (176, 120, 160),
         'spur': (214, 138, 92), 'copper': (120, 150, 120), 'pin-hole': (140, 110, 170)}
HEX = {k: '#%02X%02X%02X' % v for k, v in WARNA.items()}
NAMA_FITUR = ['luas', 'keliling', 'rasio lebar/tinggi', 'kebulatan', 'rata2 selisih', 'simpangan selisih',
              'maks selisih', 'rata2 test', 'simpangan test', 'rata2 gradien', 'simpangan gradien'] + \
             ['momen Hu %d' % i for i in range(1, 8)]
BASE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(BASE, 'histori.csv')
MAKS_SISI = 1024  # resize: sisi terpanjang citra unggahan

# palet
CREAM, CREAM2, SAGE, SAGE2, SAGE3, SAGEL = '#FBF7EC', '#F3ECD8', '#97A35A', '#7E8B47', '#5F6B33', '#C9D1A3'
PINK, PINK2, ROSE, ROSE2, INK, MUTED = '#F7D3D8', '#EFA9B6', '#D9788F', '#C9637E', '#3D4527', '#6F7656'

CMAP_ROSE = LinearSegmentedColormap.from_list('rose', [CREAM, '#F6D9DC', PINK2, ROSE, '#9E3F5C'])
CMAP_HEAT = LinearSegmentedColormap.from_list('heat', ['#FFFDF8', '#E3E8C8', SAGE, '#F2B3C0', ROSE2, '#7E2442'])

plt.rcParams.update({'font.family': 'serif', 'axes.edgecolor': SAGE2, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
                     'axes.titleweight': 'bold', 'axes.titlesize': 11})

# =====================================================  ORNAMEN SVG  =====================================================


def _rot(x, y, a):
    r = math.radians(a)
    return x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)


def lily(x, y, s=1.0, rot=0, back='#F6C3CD', front='#EE9FB2', vein='#D46F8A'):
    """Bunga lili 6 kelopak (gambar sendiri)."""
    petal = 'M0,0 C10,-11 16,-36 0,-56 C-16,-36 -10,-11 0,0Z'
    g = ['<g transform="translate(%.1f,%.1f) rotate(%d) scale(%.2f)">' % (x, y, rot, s)]
    for a in (30, 150, 270):
        g.append('<path d="%s" fill="%s" transform="rotate(%d)"/>' % (petal, back, a))
    for a in (90, 210, 330):
        g.append('<g transform="rotate(%d)"><path d="%s" fill="%s"/>'
                 '<path d="M0,-6 C2,-20 2,-34 0,-46" stroke="%s" stroke-width="1.6" fill="none"/>'
                 '<circle cx="-3" cy="-18" r="1.1" fill="%s"/><circle cx="3" cy="-24" r="1.1" fill="%s"/>'
                 '<circle cx="-2" cy="-30" r="1" fill="%s"/></g>' % (a, petal, front, vein, vein, vein, vein))
    for a in range(0, 360, 60):
        ex, ey = _rot(0, -22, a + 15)
        g.append('<line x1="0" y1="0" x2="%.1f" y2="%.1f" stroke="#E9D9A0" stroke-width="1.2"/>'
                 '<ellipse cx="%.1f" cy="%.1f" rx="2.2" ry="1.3" fill="#B8566F" transform="rotate(%d %.1f %.1f)"/>'
                 % (ex, ey, ex, ey, a + 15, ex, ey))
    g.append('<circle r="4" fill="#F5E7B0"/></g>')
    return ''.join(g)


def blossom(x, y, s=1.0, rot=0, c1='#CDA9BE', c2='#B48AA3'):
    """Bunga kecil 5 kelopak warna mauve."""
    petal = 'M0,0 C8,-6 10,-20 0,-27 C-10,-20 -8,-6 0,0Z'
    g = ['<g transform="translate(%.1f,%.1f) rotate(%d) scale(%.2f)">' % (x, y, rot, s)]
    for a in range(0, 360, 72):
        g.append('<path d="%s" fill="%s" stroke="%s" stroke-width=".8" transform="rotate(%d)"/>' % (petal, c1, c2, a))
    g.append('<circle r="4.5" fill="#F3E2A6"/><circle r="2" fill="%s"/></g>' % c2)
    return ''.join(g)


def leaf(x, y, ang, ln=26, c='#A9B67A', vein='#8A9A55'):
    return ('<g transform="translate(%.1f,%.1f) rotate(%d)"><path d="M0,0 Q%.1f,-%.1f %.1f,0 Q%.1f,%.1f 0,0Z" fill="%s"/>'
            '<path d="M2,0 L%.1f,0" stroke="%s" stroke-width=".8"/></g>'
            % (x, y, ang, ln / 2, ln / 3, ln, ln / 2, ln / 3, c, ln - 3, vein))


def rose(x, y, r, c1='#F3C1CA', c2='#E39AAB'):
    return ('<g transform="translate(%.1f,%.1f)"><circle r="%.1f" fill="%s"/>'
            '<path d="M-%.1f,0 A%.1f,%.1f 0 1 1 %.1f,%.1f" stroke="%s" stroke-width="%.1f" fill="none"/>'
            '<path d="M-%.1f,1 A%.1f,%.1f 0 1 0 %.1f,-%.1f" stroke="%s" stroke-width="%.1f" fill="none"/>'
            '<circle r="%.1f" fill="%s"/></g>'
            % (x, y, r, c1, r * .7, r * .7, r * .6, r * .5, r * .3, c2, r * .14,
               r * .45, r * .4, r * .4, r * .3, r * .2, c2, r * .12, r * .18, c2))


def bow_svg(w, h, c='#E8A6B6', c2='#D88FA0'):
    return ('<svg width="%d" height="%d" viewBox="0 0 46 30"><path d="M23 15C14 1 1 3 3 15C1 28 14 29 23 15Z" fill="%s"/>'
            '<path d="M23 15C32 1 45 3 43 15C45 28 32 29 23 15Z" fill="%s"/>'
            '<path d="M21 17L14 29L20 26L23 19Z M25 17L32 29L26 26L23 19Z" fill="%s"/>'
            '<circle cx="23" cy="15" r="4.5" fill="%s"/></svg>' % (w, h, c, c, c2, c2))


def scallop(cx, cy, rx, ry, n, k):
    """Path oval bergelombang (scalloped) untuk bingkai."""
    pts = [(cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)) for i in range(n)]
    d = 'M%.1f,%.1f ' % pts[0]
    for i in range(n):
        am = 2 * math.pi * (i + .5) / n
        c = (cx + rx * k * math.cos(am), cy + ry * k * math.sin(am))
        p = pts[(i + 1) % n]
        d += 'Q%.1f,%.1f %.1f,%.1f ' % (c[0], c[1], p[0], p[1])
    return d + 'Z'


def pattern_tile():
    """Ubin latar wallpaper mawar & daun (dipakai sebagai background CSS)."""
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240" viewBox="0 0 240 240">',
         '<g opacity=".55">',
         '<path d="M-10 175 C40 150 70 90 130 95 S205 30 250 50" stroke="#B9C48E" stroke-width="1.6" fill="none"/>',
         '<path d="M60 250 C70 210 40 200 20 170" stroke="#B9C48E" stroke-width="1.3" fill="none"/>',
         leaf(40, 150, -40), leaf(70, 118, 200, 22), leaf(100, 98, -70, 24), leaf(160, 80, 160, 24),
         leaf(195, 52, -30), leaf(30, 192, 120, 20), leaf(150, 100, 30, 18),
         rose(130, 95, 16), rose(28, 175, 10, '#F6D0D6', '#EBAFBC'), rose(212, 46, 8, '#F6D0D6', '#EBAFBC'),
         rose(200, 190, 12), leaf(185, 196, 160, 22), leaf(212, 178, -20, 20),
         '</g></svg>']
    return 'data:image/svg+xml;base64,' + base64.b64encode(''.join(s).encode()).decode()


def hero_svg():
    W, H, cx, cy = 1000, 330, 500, 168
    outer = scallop(cx, cy, 455, 145, 26, 1.075)
    rim = scallop(cx, cy, 440, 133, 26, 1.07)
    bows = ''
    for a in (-90, 90, 0, 180, -35, -145, 35, 145):
        bx, by = cx + 452 * math.cos(math.radians(a)) * .985, cy + 143 * math.sin(math.radians(a)) * .985
        bows += ('<g transform="translate(%.1f,%.1f) scale(.62) translate(-23,-15)">'
                 '<path d="M23 15C14 1 1 3 3 15C1 28 14 29 23 15Z M23 15C32 1 45 3 43 15C45 28 32 29 23 15Z" fill="#8C9A50" stroke="#5F6B33" stroke-width="1.2"/>'
                 '<circle cx="23" cy="15" r="4" fill="#A7B46A" stroke="#5F6B33"/></g>' % (bx, by))
    cluster_tr = (leaf(858, 52, -20, 34) + leaf(905, 92, 40, 30) + leaf(800, 40, 200, 28) +
                  blossom(790, 58, 1.05, 10) + blossom(942, 112, .85, -20) +
                  lily(872, 74, 1.15, 12) + lily(930, 50, .62, -30, '#F8D2D9', '#F1AFBE'))
    cluster_bl = (leaf(115, 260, 160, 32) + leaf(190, 300, 20, 30) + leaf(70, 230, 230, 26) +
                  blossom(92, 300, .9, 30, '#F8E6EA', '#E8BFCB') +
                  lily(140, 278, 1.0, -20, '#FBE3E8', '#F3BDCB') + lily(210, 266, .95, 25) +
                  blossom(60, 260, .7, 0))
    trace = ('<path d="M330 262 H420 l10 -8 h40 l10 8 H520 l10 8 h40 l10 -8 H670" stroke="#D9788F" stroke-width="2.2" fill="none"/>'
             '<circle cx="330" cy="262" r="4" fill="#97A35A"/><circle cx="670" cy="262" r="4" fill="#97A35A"/>'
             '<circle cx="420" cy="262" r="3" fill="#C9A96A"/><circle cx="580" cy="262" r="3" fill="#C9A96A"/>'
             '<path d="M492 270 l8 -8 m0 8 l-8 -8" stroke="#C9637E" stroke-width="2"/>')
    return (
        '<svg viewBox="0 0 %d %d" width="100%%" preserveAspectRatio="xMidYMid meet" role="img" aria-label="PCB Atelier">'
        '<defs>'
        '<linearGradient id="hfr" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#A9B56C"/>'
        '<stop offset=".5" stop-color="#8E9B51"/><stop offset="1" stop-color="#76843F"/></linearGradient>'
        '<pattern id="hgi" width="9" height="9" patternUnits="userSpaceOnUse"><rect width="9" height="9" fill="#FADDE2"/>'
        '<rect width="4.5" height="9" fill="#F3C3CC" opacity=".55"/><rect width="9" height="4.5" fill="#F3C3CC" opacity=".55"/></pattern>'
        '<radialGradient id="hpk" cx=".5" cy=".45" r=".6"><stop offset="0" stop-color="#FBE1E4"/>'
        '<stop offset="1" stop-color="#F2C2CA"/></radialGradient>'
        '<filter id="hsh" x="-10%%" y="-10%%" width="120%%" height="130%%"><feDropShadow dx="0" dy="6" stdDeviation="7" flood-color="#5F6B33" flood-opacity=".28"/></filter>'
        '</defs>'
        '<path d="%s" fill="url(#hfr)" stroke="#5F6B33" stroke-width="2" filter="url(#hsh)"/>'
        '<path d="%s" fill="none" stroke="#C3CD92" stroke-width="2" opacity=".8"/>'
        '<ellipse cx="%d" cy="%d" rx="408" ry="117" fill="none" stroke="#5F6B33" stroke-width="1.5" opacity=".6"/>'
        '%s'
        '<ellipse cx="%d" cy="%d" rx="398" ry="110" fill="#FFFDF8"/>'
        '<ellipse cx="%d" cy="%d" rx="392" ry="105" fill="url(#hgi)"/>'
        '<ellipse cx="%d" cy="%d" rx="372" ry="92" fill="#FFFDF8"/>'
        '<ellipse cx="%d" cy="%d" rx="366" ry="87" fill="url(#hpk)"/>'
        '<text x="%d" y="150" text-anchor="middle" font-family="Pinyon Script, Great Vibes, cursive" font-size="78" fill="#3D4527">PCB Atelier</text>'
        '<text x="%d" y="196" text-anchor="middle" font-family="Playfair Display, Georgia, serif" font-style="italic" font-size="21" fill="#6F7656" letter-spacing="1.5">'
        'Deteksi Jalur PCB Putus dengan Segmentasi Citra</text>'
        '<text x="%d" y="226" text-anchor="middle" font-family="Lora, Georgia, serif" font-size="13" fill="#97A35A" letter-spacing="4">'
        'THRESHOLDING · MORFOLOGI · FITUR BENTUK · DEEPPCB</text>'
        '%s%s%s</svg>'
        % (W, H, outer, rim, cx, cy, bows, cx, cy, cx, cy, cx, cy, cx, cy, cx, cx, cx, trace, cluster_tr, cluster_bl))


def flower_icon(size=34):
    return ('<svg width="%d" height="%d" viewBox="-30 -30 60 60">%s</svg>'
            % (size, size, lily(0, 0, .5, 0)))


TILE = pattern_tile()

# =====================================================  CSS  =====================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Pinyon+Script&family=Playfair+Display:ital,wght@0,500;0,600;1,500&family=Lora:ital,wght@0,400;0,500;0,600;1,400&display=swap');
:root{--cream:#FBF7EC;--cream2:#F3ECD8;--sage:#97A35A;--sage2:#7E8B47;--sage3:#5F6B33;--sagel:#C9D1A3;
--pink:#F7D3D8;--pink2:#EFA9B6;--rose:#D9788F;--rose2:#C9637E;--ink:#3D4527;--muted:#6F7656;
--script:'Pinyon Script','Great Vibes',cursive;--head:'Playfair Display',Georgia,serif;--body:'Lora',Georgia,serif;}
html{font-size:15.5px;}
.stApp{background-color:#FBF6EA;background-image:url("__TILE__");background-size:240px 240px;font-family:var(--body);color:var(--ink);}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stMainBlockContainer"],.block-container{max-width:1180px;padding:.6rem 2rem 3rem 2rem;}
.stMarkdown p,.stMarkdown li,label,[data-testid="stWidgetLabel"] p{font-family:var(--body);color:var(--ink);}
h1,h2,h3,h4{font-family:var(--head) !important;color:var(--ink) !important;}

/* ---------- hero ---------- */
.hero{margin:-.4rem auto .2rem;max-width:1040px;}
.hero svg{display:block;}

/* ---------- panel / kartu ---------- */
.panel-h{display:flex;align-items:center;gap:.55rem;margin:1.3rem 0 .5rem;}
.panel-h .t{font-family:var(--head);font-size:1.55rem;font-weight:600;color:var(--ink);line-height:1.1;}
.panel-h .s{font-family:var(--body);font-style:italic;color:var(--muted);font-size:.98rem;}
.vine{height:10px;margin:.15rem 0 .9rem;background:
 radial-gradient(circle,var(--pink2) 2.6px,transparent 3.4px) 0 50%/22px 10px repeat-x,
 linear-gradient(var(--sagel),var(--sagel)) 0 50%/100% 1.5px no-repeat;}
.card{background:#FFFDF8ee;border:1.5px solid var(--sagel);border-radius:22px;padding:1rem 1.2rem;margin:.4rem 0 .8rem;
 box-shadow:0 0 0 5px #FFFDF8cc,0 0 0 6.5px var(--pink),0 10px 24px #5F6B3318;}
.note{border:1.6px dashed var(--pink2);border-radius:16px;background:#FFFDF8e6;padding:.75rem 1rem;margin:.4rem 0;color:var(--ink);}
.note b{color:var(--rose2);}

/* ---------- stepper alur ---------- */
.flow{display:flex;flex-wrap:wrap;gap:.3rem;align-items:center;justify-content:center;margin:.2rem 0 .3rem;}
.flow .st{display:flex;align-items:center;gap:.35rem;white-space:nowrap;background:#FFFDF8;border:1.5px solid var(--sagel);border-radius:999px;
 padding:.25rem .75rem .25rem .28rem;font-size:.84rem;color:var(--muted);}
.flow .st i{font-style:normal;display:inline-grid;place-items:center;width:24px;height:24px;border-radius:50%;
 background:var(--cream2);color:var(--sage2);font-weight:600;font-size:.8rem;}
.flow .st.on{border-color:var(--sage);color:var(--ink);}
.flow .st.on i{background:var(--sage);color:#fff;}
.flow .ar{color:var(--pink2);font-size:1rem;}

/* ---------- cameo KPI ---------- */
.cameos{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:.6rem 0 .4rem;}
.cameo{position:relative;text-align:center;padding:1.05rem .6rem .9rem;border-radius:50%/42%;
 background:radial-gradient(ellipse at 50% 40%,#FDE7EA,#F3C6CE);
 box-shadow:0 0 0 4px #FFFDF8,0 0 0 10px var(--sage),0 0 0 11.5px var(--sage3),0 10px 20px #5F6B3330;margin:12px;}
.cameo .v{font-family:var(--head);font-size:2rem;font-weight:600;color:var(--ink);line-height:1.1;}
.cameo .k{font-size:.82rem;letter-spacing:.08em;text-transform:uppercase;color:var(--sage3);}
.cameo.alert{background:radial-gradient(ellipse at 50% 40%,#FBD9DF,#EBA2B2);}
.cameo.alert .v{color:#8E2F4C;}
@media (max-width:900px){.cameos{grid-template-columns:repeat(2,1fr);}}

/* ---------- sidebar: polkadot sage ---------- */
[data-testid="stSidebar"]{background-color:#97A35A;
 background-image:radial-gradient(circle,#F9CDD3 8px,transparent 9px),radial-gradient(circle,#F9CDD3 8px,transparent 9px);
 background-size:82px 82px;background-position:0 0,41px 41px;border-right:3px solid #5F6B33;}
[data-testid="stSidebarUserContent"]{background:#FFFDF8f2;margin:.7rem .7rem 1rem;border-radius:26px;padding:1rem 1rem 1.2rem !important;
 box-shadow:0 0 0 4px #F7D3D8,0 0 0 6px #5F6B33,0 12px 26px #2E342040;}
.side-logo{text-align:center;margin-bottom:.4rem;}
.side-logo .n{font-family:var(--script);font-size:2.3rem;color:var(--ink);line-height:1;}
.side-logo .s{font-size:.8rem;letter-spacing:.14em;text-transform:uppercase;color:var(--sage2);}
.side-sec{font-family:var(--head);font-weight:600;font-size:1.05rem;color:var(--rose2);margin:.9rem 0 .2rem;
 border-bottom:1.5px dotted var(--pink2);padding-bottom:.15rem;}

/* ---------- tabs (baru & lama) ---------- */
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none;}
[role="tablist"]{gap:.35rem;flex-wrap:wrap;justify-content:center;background:#FFFDF8e6;border-radius:999px;
 padding:.35rem;border:1.5px solid var(--sagel);box-shadow:0 6px 16px #5F6B3314;border-bottom:1.5px solid var(--sagel) !important;}
[role="tablist"]>[role="tab"]{background:transparent;border-radius:999px;padding:.38rem 1.05rem;margin:0;border:none;cursor:pointer;}
[role="tablist"]>[role="tab"] p{font-family:var(--body);font-size:.97rem;color:var(--muted);margin:0;}
[role="tablist"]>[role="tab"]:hover{background:var(--pink);}
[role="tablist"]>[role="tab"][aria-selected="true"]{background:var(--sage);box-shadow:inset 0 0 0 2px var(--sage3);}
[role="tablist"]>[role="tab"][aria-selected="true"] p{color:#FFFDF8 !important;font-weight:600;}
[role="tablist"]>[role="tab"]::after,[role="tablist"]>[role="tab"]::before{display:none !important;}
/* ---------- widget ---------- */
[data-testid="stFileUploader"] section{border:2px dashed var(--sage);border-radius:22px;background:#FBE3E7cc;}
.stButton>button,.stDownloadButton>button{background:var(--sage);color:#FFFDF8;border:2px solid var(--sage3);border-radius:999px;
 font-family:var(--body);font-weight:600;padding:.4rem 1.2rem;box-shadow:0 3px 0 var(--sage3);}
.stButton>button:hover,.stDownloadButton>button:hover{background:var(--rose);border-color:var(--rose2);color:#fff;box-shadow:0 3px 0 var(--rose2);}
.stButton>button p,.stDownloadButton>button p{color:inherit;}
[data-testid="stImage"] img{border:5px solid #FFFDF8;outline:2.5px solid var(--sage);border-radius:16px;box-shadow:0 8px 18px #5F6B3326;}
[data-testid="stImageCaption"],[data-testid="stCaptionContainer"]{font-family:var(--body);font-style:italic;color:var(--muted) !important;text-align:center;}
[data-testid="stExpander"] details{border:1.5px solid var(--sagel);border-radius:18px;background:#FFFDF8ee;}
[data-testid="stExpander"] summary p{font-family:var(--head);font-weight:600;color:var(--ink);}
[data-testid="stDataFrame"]{border:1.5px solid var(--sagel);border-radius:14px;overflow:hidden;}
[data-testid="stAlert"]{border-radius:16px;}
[data-testid="stPyplot"] img,[data-testid="stImage"].plot img{outline:none;border:none;box-shadow:none;}

/* ---------- kartu cacat ---------- */
.defect{position:relative;background:#FFFDF8;border:1.6px solid var(--sagel);border-left:7px solid var(--c);border-radius:18px;
 padding:.75rem 1rem .8rem;margin:.2rem 0 .8rem;box-shadow:0 6px 16px #5F6B3314;}
.defect .no{font-size:.8rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);}
.defect .j{font-family:var(--head);font-size:1.45rem;font-weight:600;color:var(--c);}
.defect .id{font-style:italic;color:var(--muted);}
.defect .bar{height:8px;border-radius:99px;background:var(--cream2);margin:.45rem 0 .3rem;overflow:hidden;}
.defect .bar span{display:block;height:100%;background:linear-gradient(90deg,var(--pink2),var(--c));border-radius:99px;}
.defect .bow{position:absolute;top:-13px;right:16px;}
.chip{display:inline-block;background:var(--cream2);border:1px solid var(--sagel);border-radius:999px;padding:.05rem .7rem;margin:.1rem .2rem .1rem 0;font-size:.88rem;}
.chip.c{background:var(--c);color:#fff;border-color:transparent;}
.legend{display:flex;flex-wrap:wrap;gap:.35rem .9rem;justify-content:center;margin:.3rem 0 .1rem;font-size:.88rem;}
.legend span{display:inline-flex;align-items:center;gap:.35rem;}
.legend b{width:12px;height:12px;border-radius:3px;display:inline-block;}

/* ---------- jalur putus ---------- */
.open-hero{display:flex;gap:1rem;align-items:center;background:linear-gradient(120deg,#FDE8EB,#FFFDF8);border:1.6px solid var(--pink2);
 border-radius:22px;padding:.9rem 1.2rem;margin:.3rem 0 .8rem;}
.open-hero .big{font-family:var(--head);font-size:2.6rem;font-weight:600;color:#8E2F4C;line-height:1;}
.open-hero .txt{color:var(--ink);}
.math-cap{font-size:.92rem;color:var(--muted);}

.footer{text-align:center;margin-top:2.2rem;color:var(--muted);font-size:.92rem;}
.footer .n{font-family:var(--script);font-size:1.9rem;color:var(--ink);}
</style>
""".replace('__TILE__', TILE)
st.markdown(CSS, unsafe_allow_html=True)


def judul(teks, sub=""):
    st.markdown('<div class="panel-h">%s<div><div class="t">%s</div>%s</div></div><div class="vine"></div>'
                % (flower_icon(36), teks, '<div class="s">%s</div>' % sub if sub else ''), unsafe_allow_html=True)


def note(html):
    st.markdown('<div class="note">%s</div>' % html, unsafe_allow_html=True)

# =====================================================  MODEL  =====================================================

# =====================================================
# MEMUAT MODEL RANDOM FOREST
# =====================================================

BASE = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE,
    "models",
    "pcb_classifier.pkl"
)

@st.cache_resource
def muat_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}. "
            "Pastikan pcb_classifier.pkl sudah diunggah "
            "ke folder models pada GitHub."
        )

    data_model = joblib.load(MODEL_PATH)

    # Model disimpan sebagai dictionary pada notebook Tahap 12
    if isinstance(data_model, dict):
        model = data_model["model"]
        feature_columns = data_model["feature_columns"]
    else:
        raise ValueError(
            "Format file model tidak sesuai. "
            "Model harus berupa dictionary berisi "
            "'model' dan 'feature_columns'."
        )

    return model, feature_columns


M, FEATURE_COLUMNS = muat_model()
# =====================================================  PENGOLAHAN CITRA  =====================================================


def minmax(a):
    a = a.astype(np.float64)
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def ekstrak_box(test, temp, x1, y1, x2, y2, pad=10):
    c_test = test[max(y1 - pad, 0):y2 + pad, max(x1 - pad, 0):x2 + pad]
    c_temp = temp[max(y1 - pad, 0):y2 + pad, max(x1 - pad, 0):x2 + pad]
    n_test, n_temp = minmax(c_test), minmax(c_temp)
    D = np.abs(n_test - n_temp)
    G = cv2.GaussianBlur(D, (5, 5), 0)
    G8 = (G * 255).astype(np.uint8)
    _, mask = cv2.threshold(G8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (lab == k).astype(np.uint8) * 255
    luas = float(np.sum(mask > 0))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keliling = cv2.arcLength(max(cnts, key=cv2.contourArea), True) if cnts else 0.0
    h, w = mask.shape
    rasio = w / h
    bulat = 4 * np.pi * luas / (keliling ** 2 + 1e-9)
    area_sel = D[mask > 0] if luas > 0 else np.array([0.0])
    mean_D, std_D, max_D = area_sel.mean(), area_sel.std(), D.max()
    mean_T, std_T = n_test.mean(), n_test.std()
    hu = cv2.HuMoments(cv2.moments(mask)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    gx = cv2.Sobel(n_test, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(n_test, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    mean_g, std_g = grad.mean(), grad.std()
    kecil = cv2.resize((n_test * 255).astype(np.uint8), (32, 32))
    h_vec = hog(kecil, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(1, 1))
    return np.concatenate([[luas, keliling, rasio, bulat, mean_D, std_D, max_D,
                            mean_T, std_T, mean_g, std_g], hu, h_vec])


def proses(test, temp, min_area, merge, thr):
    Nt, Nm = minmax(test), minmax(temp)
    D = np.abs(Nt - Nm)
    G = cv2.GaussianBlur(D, (5, 5), 0)
    G8 = (G * 255).astype(np.uint8)
    if thr is None:
        t, m = cv2.threshold(G8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        t, m = cv2.threshold(G8, thr, 255, cv2.THRESH_BINARY)
    mo = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mm = cv2.dilate(mo, np.ones((merge, merge), np.uint8))
    n, lab, st_, _ = cv2.connectedComponentsWithStats(mm)
    H, W = test.shape
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st_[i]
        if a >= min_area:
            boxes.append((max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)))
    gx = cv2.Sobel(Nt, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(Nt, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    return dict(Nt=Nt, Nm=Nm, D=D, G=G, G8=G8, t=float(t), m=m, mo=mo, mm=mm, grad=grad, boxes=boxes)


def baca_upload(f):
    return cv2.imdecode(np.frombuffer(f.read(), np.uint8), 0)


def resize_maks(img, maks=MAKS_SISI):
    h, w = img.shape[:2]
    s = maks / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def png_bytes(rgb):
    ok, buf = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def gray2rgb(a01):
    return cv2.cvtColor((np.clip(a01, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def warnai(a01, cmap):
    return (cmap(np.clip(a01, 0, 1))[:, :, :3] * 255).astype(np.uint8)


def prediksi(test, temp, box, model_name):
    f = ekstrak_box(test, temp, *box)
    if model_name == "Random Forest":
        p = M['rf'].predict_proba([f])[0]
        cls = M['rf'].classes_
    else:
        p = M['svm'].predict_proba([(f - M['mu']) / M['sd']])[0]
        cls = M['svm'].classes_
    return f, p, cls


def gambar_kotak(base_gray, items, label_on=True, tebal=2):
    img = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)
    for h in items:
        x1, y1, x2, y2 = h['box']
        w = WARNA[h['jenis']]
        cv2.rectangle(img, (x1, y1), (x2, y2), w, tebal)
        if label_on:
            txt = "%d %s" % (h['no'], h['jenis'])
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
            ty = max(y1 - 4, th + 4)
            cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), w, -1)
            cv2.putText(img, txt, (x1 + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 253, 248), 1, cv2.LINE_AA)
    return img


def zoom(gray, box, pad=8, size=150):
    """Potongan persegi seragam di sekitar kotak cacat (untuk kartu)."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    r = max(x2 - x1, y2 - y1) // 2 + pad
    H, W = gray.shape
    pg = cv2.copyMakeBorder(gray, r, r, r, r, cv2.BORDER_CONSTANT, value=255)
    crop = pg[cy:cy + 2 * r, cx:cx + 2 * r]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)


def fig_png(fig):
    b = io.BytesIO()
    fig.savefig(b, format='png', dpi=150, bbox_inches='tight', transparent=True)
    plt.close(fig)
    return b.getvalue()


# =====================================================  SIDEBAR  =====================================================
with st.sidebar:
    st.markdown('<div class="side-logo">%s<div class="n">PCB Atelier</div><div class="s">panel pengaturan</div></div>'
                % bow_svg(52, 34), unsafe_allow_html=True)
    st.markdown('<div class="side-sec">✿ Model</div>', unsafe_allow_html=True)
    model_pilih = st.radio("Model klasifikasi", ["Random Forest", "SVM"], horizontal=True)
    st.markdown('<div class="side-sec">✿ Segmentasi</div>', unsafe_allow_html=True)
    otsu = st.toggle("Ambang otomatis (Otsu)", value=True)
    thr_val = st.slider("Ambang selisih manual (0–255)", 0, 255, 47, disabled=otsu)
    min_area = st.slider("Luas minimum cacat (piksel)", 10, 300, 60)
    merge = st.slider("Gabungkan potongan dekat (piksel)", 1, 25, 9)
    st.markdown('<div class="side-sec">✿ Tampilan</div>', unsafe_allow_html=True)
    kelas_tampil = st.multiselect("Kelas yang ditampilkan", URUT, default=URUT)
    label_on = st.toggle("Label pada gambar", value=True)
    st.markdown('<div class="note"><b>Cara pakai</b><br>1. Pilih contoh DeepPCB atau unggah test + template.<br>'
                '2. Lihat <i>Asli vs Proses</i>.<br>3. Cek <i>Lokasi Jalur Putus</i>.<br>'
                '4. Simpan ke histori, lalu unduh laporan.</div>', unsafe_allow_html=True)
    st.markdown('<div class="note" style="text-align:center"><b>Prototipe indikatif</b><br>bukan sertifikasi alat</div>',
                unsafe_allow_html=True)

# =====================================================  HERO  =====================================================
st.markdown('<div class="hero">%s</div>' % hero_svg(), unsafe_allow_html=True)

# =====================================================  SUMBER GAMBAR  =====================================================
judul("Pilih atau unggah citra", "pasangan citra test (yang diperiksa) dan template (PCB bagus)")
src_l, src_r = st.columns([1.05, 1], gap="large")
test = temp = None
nama = ""
with src_l:
    mode = st.radio("Sumber gambar", ["Contoh dari DeepPCB", "Unggah sendiri"], horizontal=True)
    if mode == "Unggah sendiri":
        f1 = st.file_uploader("PCB yang diperiksa (test)", type=['jpg', 'jpeg', 'png'])
        f2 = st.file_uploader("Template (PCB bagus)", type=['jpg', 'jpeg', 'png'])
        if f1 and f2:
            test, temp, nama = resize_maks(baca_upload(f1)), resize_maks(baca_upload(f2)), f1.name
    else:
        dfc = pd.read_csv(os.path.join(BASE, 'df_contoh.csv'), dtype={'id': str})
        pilih = st.selectbox("Pilih contoh citra", dfc['id'].unique())
        r = dfc[dfc['id'] == pilih].iloc[0]
        test = cv2.imread(os.path.join(BASE, r['test']), 0)
        temp = cv2.imread(os.path.join(BASE, r['temp']), 0)
        nama = str(pilih)
    note("Dataset: <b>DeepPCB</b> (tangsanli5201/DeepPCB). Citra unggahan di-resize ke sisi maks %d px, "
         "lalu dinormalisasi min-max ke [0, 1]." % MAKS_SISI)
with src_r:
    if test is not None and temp is not None:
        a, b = st.columns(2)
        a.image(test, caption="Test · %s" % nama, width='stretch')
        b.image(temp, caption="Template", width='stretch')
    else:
        note("Unggah <b>dua</b> gambar (test + template) untuk mulai. 🌸")

# =====================================================  PROSES  =====================================================
hasil, P, tampil = [], None, None
if test is not None and temp is not None:
    if temp.shape != test.shape:
        temp = cv2.resize(temp, (test.shape[1], test.shape[0]))
    P = proses(test, temp, min_area, merge, None if otsu else thr_val)
    for i, box in enumerate(P['boxes'], 1):
        f, p, cls = prediksi(test, temp, box, model_pilih)
        k = int(cls[np.argmax(p)])
        hasil.append(dict(no=i, box=box, kode=k, jenis=NAMA[k], conf=float(p.max()), prob=p, cls=cls, fitur=f))
hasil_v = [h for h in hasil if h['jenis'] in kelas_tampil]
opens = [h for h in hasil if h['jenis'] == 'open']
if P is not None:
    tampil = gambar_kotak(test, hasil_v, label_on)

# stepper alur sistem
langkah = ["Unggah", "Resize & normalisasi", "Segmentasi", "Fitur bentuk", "Klasifikasi", "Visualisasi & laporan"]
on = 6 if P is not None else (1 if (test is not None or mode == "Unggah sendiri") else 0)
st.markdown('<div class="flow">' + '<span class="ar">❀</span>'.join(
    '<span class="st%s"><i>%d</i>%s</span>' % (' on' if i < on else '', i + 1, s) for i, s in enumerate(langkah)) + '</div>',
    unsafe_allow_html=True)

# KPI cameo
if P is not None:
    conf = "%.1f%%" % (100 * np.mean([h['conf'] for h in hasil])) if hasil else "–"
    st.markdown(
        '<div class="cameos">'
        '<div class="cameo"><div class="v">%d</div><div class="k">kandidat cacat</div></div>'
        '<div class="cameo alert"><div class="v">%d</div><div class="k">dugaan jalur putus</div></div>'
        '<div class="cameo"><div class="v">%s</div><div class="k">keyakinan rata-rata</div></div>'
        '<div class="cameo"><div class="v">%.1f%%</div><div class="k">akurasi %s</div></div>'
        '</div>' % (len(hasil), len(opens), conf, 100 * M['acc'][model_pilih], 'RF' if model_pilih == 'Random Forest' else 'SVM'),
        unsafe_allow_html=True)

st.write("")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["🔍 Asli vs Proses", "✂ Lokasi Jalur Putus", "🎀 Hasil Prediksi",
                                               "∑ Matematika", "✦ Evaluasi Model", "💌 Histori & Laporan"])

# ---------------- TAB 1 : ASLI VS PROSES ----------------
with tab1:
    if P is None:
        note("Pilih atau unggah sepasang gambar (test + template) dulu ya 🌸")
    else:
        judul("Citra asli vs hasil proses", "selisih → Gaussian → ambang → morfologi → deteksi")
        heat = warnai(P['G8'] / 255.0 / max(P['G8'].max() / 255.0, 1e-9), CMAP_HEAT)
        over = cv2.addWeighted(cv2.cvtColor(test, cv2.COLOR_GRAY2RGB), 0.5, heat, 0.5, 0)
        mask_rgb = np.full((*P['mo'].shape, 3), (251, 247, 236), np.uint8)
        mask_rgb[P['mo'] > 0] = (201, 99, 126)
        a, b, c = st.columns(3)
        a.image(test, caption="① Test (asli)", width='stretch')
        b.image(temp, caption="② Template (asli)", width='stretch')
        c.image(heat, caption="③ Heatmap |Test − Template|", width='stretch')
        d, e, f_ = st.columns(3)
        d.image(over, caption="④ Heatmap di atas test", width='stretch')
        e.image(mask_rgb, caption="⑤ Mask cacat (ambang + morfologi)", width='stretch')
        f_.image(tampil, caption="⑥ Hasil deteksi + prediksi", width='stretch')
        st.markdown('<div class="legend">' + ''.join('<span><b style="background:%s"></b>%s</span>' % (HEX[k], k) for k in URUT)
                    + '</div>', unsafe_allow_html=True)
        st.caption("Ambang yang dipakai: t = %.0f (%s) · ukuran citra %d×%d px"
                   % (P['t'], "Otsu otomatis" if otsu else "manual", test.shape[1], test.shape[0]))

# ---------------- TAB 2 : LOKASI JALUR PUTUS ----------------
with tab2:
    if P is None:
        note("Belum ada gambar yang diuji 🌸")
    else:
        judul("Lokasi dugaan jalur putus", "fokus kelas <b>open</b> sesuai judul proyek")
        if opens:
            st.markdown('<div class="open-hero"><div class="big">%d</div><div class="txt"><b>titik dugaan jalur putus</b> ditemukan '
                        'pada citra <i>%s</i>. Kotak merah mawar menandai lokasi; tanda silang di tengah adalah titik pusatnya.'
                        '</div></div>' % (len(opens), nama), unsafe_allow_html=True)
        else:
            st.markdown('<div class="open-hero"><div class="big">0</div><div class="txt">Tidak ada dugaan <b>jalur putus</b> '
                        'pada citra ini. %s</div></div>'
                        % (("Cacat lain yang terdeteksi: " + ", ".join("%s × %d" % kv for kv in Counter(h['jenis'] for h in hasil).items()))
                           if hasil else "Tidak ada kandidat cacat sama sekali."), unsafe_allow_html=True)
        # visual: citra redup + mask merah di area open
        base = cv2.cvtColor(test, cv2.COLOR_GRAY2RGB).astype(np.float32)
        base = (base * .55 + np.array([251, 247, 236]) * .45).astype(np.uint8)
        for h in opens:
            x1, y1, x2, y2 = h['box']
            roi = P['mo'][y1:y2, x1:x2] > 0
            sub = base[y1:y2, x1:x2]
            sub[roi] = (sub[roi] * .3 + np.array([201, 70, 105]) * .7).astype(np.uint8)
            cv2.rectangle(base, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (201, 70, 105), 3)
            cx_, cy_ = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.drawMarker(base, (cx_, cy_), (95, 107, 51), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(base, "#%d" % h['no'], (x1, max(y1 - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, .55, (142, 47, 76), 2, cv2.LINE_AA)
        L, R = st.columns([1.25, 1], gap="large")
        L.image(base, caption="Peta lokasi dugaan jalur putus", width='stretch')
        with R:
            if opens:
                dfo = pd.DataFrame([{'#': h['no'], 'pusat x': (h['box'][0] + h['box'][2]) // 2,
                                     'pusat y': (h['box'][1] + h['box'][3]) // 2,
                                     'lebar': h['box'][2] - h['box'][0], 'tinggi': h['box'][3] - h['box'][1],
                                     'keyakinan %': round(h['conf'] * 100, 1)} for h in opens])
                st.dataframe(dfo, width='stretch', hide_index=True)
                cols = st.columns(3)
                for i, h in enumerate(opens[:6]):
                    crop = zoom(test, h['box'], pad=12, size=180)
                    cols[i % 3].image(crop, caption="Zoom #%d" % h['no'], width='stretch')
                st.download_button("⬇ Koordinat jalur putus (CSV)", dfo.to_csv(index=False), "lokasi_jalur_putus.csv")
            else:
                note("Coba contoh lain, turunkan <b>luas minimum</b>, atau ubah ambang di sidebar bila menurut Anda "
                     "ada jalur putus yang terlewat.")
            note("Koordinat dalam piksel dengan titik (0, 0) di pojok kiri atas citra.")

# ---------------- TAB 3 : HASIL PREDIKSI ----------------
with tab3:
    if P is None:
        note("Belum ada gambar yang diuji 🌸")
    elif not hasil:
        st.info("Tidak ada kandidat cacat. Coba kecilkan luas minimum di sidebar.")
    else:
        judul("Hasil prediksi per kandidat", "%d kandidat · ditampilkan %d sesuai filter kelas" % (len(hasil), len(hasil_v)))
        st.markdown(" ".join('<span class="chip c" style="--c:%s">%s × %d</span>' % (HEX[k], k, v)
                             for k, v in Counter(h['jenis'] for h in hasil).most_common()), unsafe_allow_html=True)
        L, R = st.columns([1.1, 1], gap="large")
        L.image(tampil, caption="Seluruh cacat pada gambar (sesuai filter)", width='stretch')
        with R:
            if hasil_v:
                pilih_no = st.selectbox("Peluang tiap kelas untuk", [h['no'] for h in hasil_v],
                                        format_func=lambda n: "Cacat #%d · %s" % (n, hasil[n - 1]['jenis']))
                hh = hasil[pilih_no - 1]
                labs = [NAMA[int(c)] for c in hh['cls']]
                order = np.argsort(hh['prob'])
                fig, ax = plt.subplots(figsize=(5, 3.1))
                ax.barh([labs[i] for i in order], hh['prob'][order] * 100,
                        color=[HEX[labs[i]] if labs[i] == hh['jenis'] else PINK2 for i in order], height=.62)
                for j, i in enumerate(order):
                    ax.text(hh['prob'][i] * 100 + 1, j, "%.1f%%" % (hh['prob'][i] * 100), va='center', fontsize=9)
                ax.set_xlim(0, 112)
                ax.set_xlabel("peluang (%)")
                ax.spines[['top', 'right']].set_visible(False)
                ax.set_title("Cacat #%d → %s" % (hh['no'], hh['jenis']))
                st.image(fig_png(fig), width='stretch')
        st.write("")
        cols = st.columns(2, gap="medium")
        for idx, h in enumerate(hasil_v):
            x1, y1, x2, y2 = h['box']
            crop = zoom(test, h['box'])
            with cols[idx % 2]:
                c1, c2 = st.columns([1, 2.3])
                c1.image(crop, width='stretch')
                c2.markdown(
                    '<div class="defect" style="--c:%s"><span class="bow">%s</span>'
                    '<div class="no">Cacat #%d · kotak (%d,%d)–(%d,%d)</div>'
                    '<div class="j">%s <span class="id">· %s</span></div>'
                    '<div class="bar"><span style="width:%.0f%%"></span></div>'
                    '<div style="font-size:.9rem">keyakinan <b>%.1f%%</b> — <i>%s</i></div></div>'
                    % (HEX[h['jenis']], bow_svg(34, 22), h['no'], x1, y1, x2, y2, h['jenis'], LABEL_ID[h['jenis']],
                       h['conf'] * 100, h['conf'] * 100, INFO[h['jenis']]), unsafe_allow_html=True)
        st.write("")
        if st.button("💌 Simpan pengujian ini ke histori"):
            baru = pd.DataFrame([{
                'waktu': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'gambar': nama, 'model': model_pilih, 'jumlah_cacat': len(hasil),
                'jalur_putus': len(opens),
                'jenis': ", ".join(h['jenis'] for h in hasil),
                'keyakinan_rata2_%': round(float(np.mean([h['conf'] for h in hasil])) * 100, 1)}])
            if os.path.exists(HIST):
                lama = pd.read_csv(HIST, dtype={'gambar': str})
                baru = pd.concat([lama, baru], ignore_index=True)
            baru.to_csv(HIST, index=False)
            st.success("Tersimpan di histori ✦")

# ---------------- TAB 4 : MATEMATIKA ----------------
with tab4:
    judul("Dasar matematika tiap tahap", "dari normalisasi sampai klasifikasi")
    if P is None:
        note("Pilih gambar dulu supaya tiap tahap bisa ditampilkan 🌸")
    with st.expander("1. Normalisasi min-max", expanded=True):
        st.latex(r"x' = \dfrac{x - x_{\min}}{x_{\max} - x_{\min}}")
        st.markdown("Nilai piksel 0 sampai 255 dipetakan ke selang [0, 1] supaya gambar dengan pencahayaan berbeda tetap sebanding.")
        if P is not None:
            x, y = st.columns(2)
            x.image(gray2rgb(P['Nt']), caption="Test ternormalisasi", width='stretch')
            y.image(gray2rgb(P['Nm']), caption="Template ternormalisasi", width='stretch')
    with st.expander("2. Selisih citra"):
        st.latex(r"D(x,y) = \left| T(x,y) - R(x,y) \right|")
        st.markdown("Bagian yang sama bernilai mendekati 0 (gelap). Bagian yang berbeda, yaitu cacat, bernilai besar (terang).")
        if P is not None:
            st.image(gray2rgb(P['D']), caption="D = |Test − Template|", width=420)
    with st.expander("3. Filter Gaussian (konvolusi)"):
        st.latex(r"G = D * g,\qquad g(x,y) = \dfrac{1}{2\pi\sigma^{2}}\, e^{-\frac{x^{2}+y^{2}}{2\sigma^{2}}}")
        st.latex(r"(D*g)(x,y)=\sum_{i}\sum_{j} D(i,j)\, g(x-i,\,y-j)")
        st.markdown("Konvolusi menggeser kernel (matriks 5×5) ke seluruh gambar untuk meredam noise kecil.")
        if P is not None:
            st.image(gray2rgb(P['G']), caption="Hasil Gaussian", width=420)
    with st.expander("4. Gradien dan operator Sobel"):
        st.latex(r"\nabla f = \left(\dfrac{\partial f}{\partial x},\ \dfrac{\partial f}{\partial y}\right),\qquad |\nabla f| = \sqrt{f_x^{2} + f_y^{2}}")
        st.latex(r"S_x=\begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix},\qquad S_y=S_x^{\top}")
        st.markdown("Turunan parsial dihampiri dengan kernel Sobel. Nilai |∇f| yang besar menandai tepi jalur.")
        if P is not None:
            g = P['grad']
            st.image(warnai(g / (g.max() + 1e-9), CMAP_HEAT), caption="Besar gradien |∇f| pada gambar test", width=420)
    with st.expander("5. Ambang Otsu"):
        st.latex(r"\sigma_B^{2}(t) = \omega_0(t)\,\omega_1(t)\,\big[\mu_0(t) - \mu_1(t)\big]^{2},\qquad t^{*} = \arg\max_{t}\ \sigma_B^{2}(t)")
        st.markdown("Otsu mencari ambang t yang paling memisahkan dua kelompok piksel (latar dan cacat).")
        if P is not None:
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            ax.hist(P['G8'].ravel(), bins=64, color=PINK2, edgecolor=ROSE, linewidth=.4)
            ax.axvline(P['t'], color=SAGE3, ls="--", lw=2)
            ax.set_yscale("log")
            ax.text(P['t'] + 3, .85, " t = %.0f" % P['t'], color=SAGE3, transform=ax.get_xaxis_transform())
            ax.set_xlabel("intensitas selisih (0–255)")
            ax.set_ylabel("jumlah piksel (log)")
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title("Histogram selisih dan ambang t = %.0f" % P['t'])
            st.image(fig_png(fig), width=620)
    with st.expander("6. Morfologi (operasi himpunan)"):
        st.latex(r"A \ominus B = \{z \mid B_z \subseteq A\},\qquad A \oplus B = \{z \mid B_z \cap A \neq \varnothing\}")
        st.latex(r"A \circ B = (A \ominus B) \oplus B \quad \text{(opening)}")
        st.markdown("Erosi lalu dilasi (opening) membuang bintik kecil. Dilasi tambahan menggabungkan potongan yang berdekatan.")
        if P is not None:
            x, y, z = st.columns(3)
            x.image(P['m'], caption="Hasil ambang", width='stretch')
            y.image(P['mo'], caption="Setelah opening", width='stretch')
            z.image(P['mm'], caption="Setelah dilasi (penggabung)", width='stretch')
    with st.expander("7. Fitur bentuk: geometri dan momen Hu"):
        st.latex(r"\text{kebulatan} = \dfrac{4\pi A}{P^{2}},\qquad \eta_{pq} = \dfrac{\mu_{pq}}{\mu_{00}^{\,1+\frac{p+q}{2}}}")
        st.markdown("Momen Hu adalah 7 kombinasi dari η yang nilainya tetap saat bentuk digeser, diputar, atau diperbesar.")
        if hasil:
            pn = st.selectbox("Pilih cacat untuk melihat vektor fiturnya", [h['no'] for h in hasil],
                              format_func=lambda n: "Cacat #%d · %s" % (n, hasil[n - 1]['jenis']), key="fitur_no")
            ff = hasil[pn - 1]['fitur']
            z = (ff - M['mu']) / M['sd']
            dff = pd.DataFrame({'fitur': NAMA_FITUR, 'nilai x': ff[:18], 'z-score': z[:18]}).round(4)
            st.dataframe(dff, width='stretch', hide_index=True)
            st.caption("Total vektor fitur = %d angka (18 fitur di atas ditambah 32 nilai HOG)." % len(ff))
    with st.expander("8. Standardisasi dan PCA (aljabar linear)"):
        st.latex(r"z = \dfrac{x-\mu}{\sigma},\qquad C = \dfrac{1}{n-1} Z^{\top} Z,\qquad C\,v_k = \lambda_k v_k")
        st.latex(r"P = Z\,V_k \quad \text{(proyeksi ke komponen utama)}")
        st.markdown("Pada eksperimen di Colab, 36 dari 50 komponen sudah menjaga 95% ragam data. "
                    "Eigenvalue terbesar adalah 6,479, lalu 5,844, 3,757, 2,482, dan 2,404.")
    with st.expander("9. Regresi softmax dan gradient descent"):
        st.latex(r"p_k = \dfrac{e^{s_k}}{\sum_j e^{s_j}},\qquad s = A W")
        st.latex(r"L = -\dfrac{1}{N}\sum_{i}\sum_{k} y_{ik}\ln p_{ik}")
        st.latex(r"\dfrac{\partial L}{\partial W} = \dfrac{1}{N} A^{\top}(P - Y),\qquad W \leftarrow W - \eta\,\dfrac{\partial L}{\partial W}")
        st.markdown("Saat W = 0 semua kelas bernilai 1/6, sehingga loss awal = ln 6 = 1,7918. Setelah 600 iterasi loss turun menjadi 0,7284.")

# ---------------- TAB 5 : EVALUASI MODEL ----------------
acc = pd.DataFrame({'akurasi': M['acc']}).round(3)
with tab5:
    judul("Evaluasi model", "data uji 20% dari kotak label DeepPCB")
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        st.markdown('<div class="cameos" style="grid-template-columns:1fr">' + ''.join(
            '<div class="cameo%s"><div class="v">%.1f%%</div><div class="k">%s</div></div>'
            % (' alert' if k == model_pilih else '', v * 100, k) for k, v in M['acc'].items()) + '</div>',
            unsafe_allow_html=True)
    with c2:
        pilih_m = st.selectbox("Confusion matrix untuk model", ["Random Forest", "SVM", "Softmax buatan sendiri"],
                               index=0 if model_pilih == "Random Forest" else 1)
        norm = st.toggle("Tampilkan proporsi per baris (recall)")
        cm = {"Random Forest": M['cm_rf'], "SVM": M['cm_svm'], "Softmax buatan sendiri": M['cm_sm']}[pilih_m]
        cmv = cm / cm.sum(1, keepdims=True) if norm else cm
        fig, ax = plt.subplots(figsize=(6.2, 4.8))
        sns.heatmap(cmv, annot=True, fmt='.2f' if norm else 'd', cmap=CMAP_ROSE, xticklabels=URUT, yticklabels=URUT,
                    linewidths=1.5, linecolor=CREAM, cbar_kws={'shrink': .75}, ax=ax, annot_kws={'fontsize': 10})
        for lbl in ax.get_yticklabels() + ax.get_xticklabels():
            if lbl.get_text() == 'open':
                lbl.set_color(ROSE2)
                lbl.set_fontweight('bold')
        ax.set_xlabel('Prediksi')
        ax.set_ylabel('Sebenarnya')
        ax.set_title("%s · akurasi %.3f" % (pilih_m, M['acc'][pilih_m]))
        cm_png = fig_png(fig)
        st.image(cm_png, width='stretch')
    tp = np.diag(cm).astype(float)
    kol, bar = cm.sum(0).astype(float), cm.sum(1).astype(float)
    prec = np.divide(tp, kol, out=np.zeros_like(tp), where=kol > 0)
    rec = np.divide(tp, bar, out=np.zeros_like(tp), where=bar > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    met = pd.DataFrame({'precision': prec, 'recall': rec, 'F1': f1, 'jumlah uji': bar.astype(int)}, index=URUT).round(3)
    L, R = st.columns([1.2, 1], gap="large")
    with L:
        st.dataframe(met, width='stretch')
        st.latex(r"\text{Precision}=\dfrac{TP}{TP+FP},\quad \text{Recall}=\dfrac{TP}{TP+FN},\quad F_1=\dfrac{2PR}{P+R}")
    with R:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        xs = np.arange(6)
        ax.bar(xs - .2, prec, .38, color=SAGE, label='precision')
        ax.bar(xs + .2, rec, .38, color=PINK2, label='recall')
        ax.set_xticks(xs, URUT, rotation=25, fontsize=8.5)
        ax.set_ylim(0, 1.25)
        ax.legend(frameon=False, fontsize=8.5, ncols=2, loc='upper center')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title("Precision & recall per kelas")
        st.image(fig_png(fig), width='stretch')
    o = URUT.index('open')
    note("<b>Kelas target (open / jalur putus)</b> pada %s: precision %.3f, recall %.3f, F1 %.3f dari %d sampel uji."
         % (pilih_m, prec[o], rec[o], f1[o], int(bar[o])))
    off = sorted([(cm[i, j], URUT[i], URUT[j]) for i in range(6) for j in range(6) if i != j], reverse=True)
    st.markdown("**Kesalahan paling sering:** " + ", ".join("%s dikira %s (%d kali)" % (b, c, a) for a, b, c in off[:3]))
    with st.expander("Kamus jenis cacat"):
        st.dataframe(pd.DataFrame({'jenis': URUT, 'nama': [LABEL_ID[k] for k in URUT],
                                   'penjelasan': [INFO[k] for k in URUT]}), width='stretch', hide_index=True)
    st.caption("Evaluasi memakai kotak cacat dari label DeepPCB (20% data uji). Detektor otomatis belum dievaluasi terpisah.")

# ---------------- TAB 6 : HISTORI & LAPORAN ----------------
with tab6:
    judul("Histori pengujian & laporan")
    if hasil:
        dfh = pd.DataFrame([{'no': h['no'], 'jenis': h['jenis'], 'keyakinan_%': round(h['conf'] * 100, 1),
                             'x1': h['box'][0], 'y1': h['box'][1], 'x2': h['box'][2], 'y2': h['box'][3]} for h in hasil])
        st.markdown("**Ekspor hasil gambar saat ini**")
        e1, e2, _ = st.columns([1, 1, 1.2])
        e1.download_button("⬇ Gambar hasil (PNG)", png_bytes(tampil), "hasil_deteksi.png", mime="image/png")
        e2.download_button("⬇ Tabel cacat (CSV)", dfh.to_csv(index=False), "cacat_gambar_ini.csv")
    if os.path.exists(HIST):
        h = pd.read_csv(HIST, dtype={'gambar': str})
        L, R = st.columns([1.5, 1], gap="large")
        with L:
            st.dataframe(h, width='stretch', hide_index=True)
        with R:
            fig, ax = plt.subplots(figsize=(4.4, 3))
            xs = np.arange(len(h))
            ax.bar(xs, h['jumlah_cacat'], .55, color=SAGEL, label='total cacat')
            ax.set_xlim(-.8, max(len(h), 4) - .2)
            if 'jalur_putus' in h:
                ax.bar(xs, h['jalur_putus'], .55, color=ROSE, label='jalur putus')
            ax.set_xticks(xs, [str(g)[:8] for g in h['gambar']], rotation=40, fontsize=7.5)
            ax.legend(frameon=False, fontsize=8)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title("Cacat per pengujian")
            hist_png = fig_png(fig)
            st.image(hist_png, width='stretch')
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ Unduh histori (CSV)", h.to_csv(index=False), "histori_pengujian.csv")

        def b64(bts):
            return base64.b64encode(bts).decode()
        img_html = ""
        if hasil:
            img_html = ("<h2>Gambar terakhir: %s</h2><img src='data:image/png;base64,%s'>"
                        "<h3>Rincian cacat</h3>%s" % (nama, b64(png_bytes(tampil)), dfh.to_html(index=False)))
        rep = (
            "<html><head><meta charset='utf-8'><title>Laporan PCB Atelier</title><style>"
            "body{font-family:Georgia,serif;max-width:920px;margin:2rem auto;padding:2rem 2.4rem;background:#FBF7EC;color:#3D4527;"
            "border:2px solid #97A35A;border-radius:28px;box-shadow:0 0 0 8px #F7D3D8}"
            "h1{font-style:italic;text-align:center;color:#3D4527;border-bottom:2px dotted #EFA9B6;padding-bottom:.6rem}"
            "h2,h3{color:#C9637E}table{border-collapse:collapse;width:100%%;margin:.6rem 0}"
            "th{background:#97A35A;color:#fff;padding:6px}td{border-bottom:1px solid #C9D1A3;padding:5px;text-align:center}"
            "img{max-width:100%%;border:4px solid #fff;outline:2px solid #97A35A;border-radius:12px}"
            ".k{display:inline-block;background:#F7D3D8;border-radius:999px;padding:.2rem .9rem;margin:.2rem}"
            ".foot{text-align:center;font-style:italic;color:#6F7656;margin-top:2rem}</style></head><body>"
            "<h1>Laporan Deteksi Jalur PCB Putus</h1>"
            "<p style='text-align:center'><span class='k'>Dataset: DeepPCB</span><span class='k'>Model aktif: %s</span>"
            "<span class='k'>Dibuat: %s</span></p>"
            "<h2>Akurasi model</h2>%s<h3>Confusion matrix (%s)</h3><img src='data:image/png;base64,%s'>"
            "<h2>Histori pengujian</h2>%s%s"
            "<p class='foot'>Metode: thresholding (Otsu) + morfologi + fitur bentuk (geometri, momen Hu, HOG) + RF/SVM.<br>"
            "Prototipe indikatif, bukan sertifikasi alat.</p></body></html>"
            % (model_pilih, datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), acc.to_html(), pilih_m, b64(cm_png),
               h.to_html(index=False), img_html))
        d2.download_button("⬇ Unduh laporan (HTML)", rep, "laporan_pcb.html", mime="text/html")
        if d3.button("🗑 Hapus histori"):
            os.remove(HIST)
            st.rerun()
    else:
        note("Belum ada histori. Lakukan pengujian lalu klik <b>Simpan pengujian ini ke histori</b> di tab Hasil Prediksi.")
    st.caption("Histori di server gratis bisa hilang saat restart, jadi unduh CSV-nya sebelum dikumpulkan.")

st.markdown('<div class="footer"><div class="vine"></div>%s<div class="n">PCB Atelier</div>'
            '✦ Prototipe indikatif, bukan sertifikasi alat · Dataset DeepPCB ✦</div>' % flower_icon(40),
            unsafe_allow_html=True)
