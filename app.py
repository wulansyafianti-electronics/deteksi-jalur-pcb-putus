"""PCB Atelier — Deteksi Jalur PCB Putus dengan Segmentasi Citra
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


# ===================================================== MODEL: COLAB TAHAP 12 =====================================================
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "models", "pcb_classifier.pkl")
HIST = os.path.join(BASE, "histori.csv")
MAKS_SISI = 640  # sama dengan Colab Tahap 10

FEATURE_COLUMNS = [
    "area", "perimeter", "aspect_ratio", "extent", "solidity",
    "mean_difference", "std_difference", "pixel_density"
]
LABELS = {0: "Other Defect", 1: "Open"}
LABEL_COLORS = {0: (120, 130, 85), 1: (201, 70, 105)}

@st.cache_resource
def muat_model():
    if not os.path.exists(MODEL_PATH):
        return None, None, "Model tidak ditemukan. Letakkan models/pcb_classifier.pkl di samping app.py."
    try:
        saved = joblib.load(MODEL_PATH)
        if not isinstance(saved, dict) or "model" not in saved or "feature_columns" not in saved:
            return None, None, "Format model harus dictionary berisi 'model' dan 'feature_columns'."
        model = saved["model"]
        columns = list(saved["feature_columns"])
        if columns != FEATURE_COLUMNS:
            return model, columns, "Urutan fitur model berbeda dari Colab Tahap 11. Latih ulang dan ekspor model."
        return model, columns, None
    except Exception as exc:
        return None, None, "Gagal memuat model: %s" % exc

M, MODEL_FEATURES, MODEL_ERROR = muat_model()

# ===================================================== PENGOLAHAN CITRA: IDENTIK DENGAN COLAB =====================================================
def minmax(a):
    a = a.astype(np.float64)
    return (a - a.min()) / (a.max() - a.min() + 1e-9)

def preprocess_pair(template, tested):
    """Colab Tahap 10: grayscale -> resize max 640 -> Gaussian -> absdiff -> Otsu -> opening -> closing."""
    if template.shape != tested.shape:
        tested = cv2.resize(tested, (template.shape[1], template.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = template.shape
    scale = min(1.0, 640.0 / max(h, w))
    if scale < 1:
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        template = cv2.resize(template, (nw, nh), interpolation=cv2.INTER_AREA)
        tested = cv2.resize(tested, (nw, nh), interpolation=cv2.INTER_AREA)

    a_blur = cv2.GaussianBlur(template, (5, 5), 0)
    b_blur = cv2.GaussianBlur(tested, (5, 5), 0)
    diff = cv2.absdiff(a_blur, b_blur)
    threshold, binary = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return template, tested, diff, binary, opened, cleaned, float(threshold)

def features_from_box(mask, diff, box):
    """Delapan fitur yang sama persis dengan Colab Tahap 11."""
    x1, y1, x2, y2 = box
    h, w = mask.shape
    x1 = max(0, min(int(x1), w - 1)); x2 = max(x1 + 1, min(int(x2), w))
    y1 = max(0, min(int(y1), h - 1)); y2 = max(y1 + 1, min(int(y2), h))
    roi = mask[y1:y2, x1:x2]
    droi = diff[y1:y2, x1:x2]
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = float(cv2.countNonZero(roi))
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    box_area = float(max(1, (x2 - x1) * (y2 - y1)))
    if contours:
        cmax = max(contours, key=cv2.contourArea)
        hull_area = float(cv2.contourArea(cv2.convexHull(cmax)))
        solidity = float(cv2.contourArea(cmax) / hull_area) if hull_area else 0.0
    else:
        solidity = 0.0
    width, height = float(x2 - x1), float(y2 - y1)
    return {
        "area": area,
        "perimeter": perimeter,
        "aspect_ratio": width / height if height else 0.0,
        "extent": area / box_area,
        "solidity": solidity,
        "mean_difference": float(np.mean(droi)) if droi.size else 0.0,
        "std_difference": float(np.std(droi)) if droi.size else 0.0,
        "pixel_density": area / box_area
    }

def proses(test, temp, min_area, merge, thr=None):
    # Test/template sudah grayscale; proses resize & preprocessing sama dengan Colab.
    temp, test, diff, binary, opened, cleaned, otsu_value = preprocess_pair(temp, test)
    if thr is not None:
        # Colab training memakai Otsu otomatis. Manual threshold hanya mengubah
        # kandidat visual; fitur tetap memakai mask Otsu agar kompatibel dengan model.
        _, candidate_mask = cv2.threshold(diff, int(thr), 255, cv2.THRESH_BINARY)
        candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    else:
        candidate_mask = cleaned

    merge = max(1, int(merge))
    merged = cv2.dilate(candidate_mask, np.ones((merge, merge), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    H, W = test.shape
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= int(min_area):
            boxes.append((max(0, x), max(0, y), min(x + w, W), min(y + h, H)))
    boxes.sort(key=lambda b: (b[1], b[0]))
    return dict(test=test, temp=temp, diff=diff, binary=binary, opened=opened,
                cleaned=cleaned, candidate_mask=candidate_mask, t=otsu_value, boxes=boxes)

def baca_upload(f):
    return cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)

def resize_maks(img, maks=640):
    h, w = img.shape[:2]
    scale = min(1.0, float(maks) / max(h, w))
    if scale < 1:
        return cv2.resize(img, (max(1, int(w*scale)), max(1, int(h*scale))), interpolation=cv2.INTER_AREA)
    return img

def prediksi(test, temp, diff, binary, box):
    feat = features_from_box(binary, diff, box)
    row = pd.DataFrame([[feat[k] for k in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    row = row.replace([np.inf, -np.inf], np.nan).fillna(0)
    probs = M.predict_proba(row)[0]
    classes = np.asarray(M.classes_, dtype=int)
    ix = int(np.argmax(probs))
    label = int(classes[ix])
    confidence = float(probs[ix])
    return feat, probs, classes, label, confidence

def gambar_hasil(base_gray, items, label_on=True):
    img = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)
    for h in items:
        x1, y1, x2, y2 = h["box"]
        color = LABEL_COLORS[h["label"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if label_on:
            text = "%d %s" % (h["no"], LABELS[h["label"]])
            cv2.putText(img, text, (x1, max(y1-5, 15)), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
    return img

def zoom(gray, box, pad=8, size=150):
    x1, y1, x2, y2 = box
    cx, cy = (x1+x2)//2, (y1+y2)//2
    r = max(x2-x1, y2-y1)//2 + pad
    pg = cv2.copyMakeBorder(gray, r, r, r, r, cv2.BORDER_CONSTANT, value=255)
    crop = pg[cy:cy+2*r, cx:cx+2*r]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)

def png_bytes(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return buf.tobytes()

def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")

# TAMBAHKAN FUNGSI INI DI BAWAH csv_bytes()
def warnai(gambar, cmap):
    gambar = np.asarray(gambar, dtype=np.float32)
    gambar = np.nan_to_num(gambar, nan=0.0)
    gambar = np.clip(gambar, 0.0, 1.0)

    warna = cmap(gambar)
    warna = (warna[:, :, :3] * 255).astype(np.uint8)

    return warna

# ===================================================== SIDEBAR — tema asli dipertahankan =====================================================
with st.sidebar:
    st.markdown('<div class="side-logo">%s<div class="n">PCB Atelier</div><div class="s">panel pengaturan</div></div>' % bow_svg(52, 34), unsafe_allow_html=True)
    st.markdown('<div class="side-sec">✿ Model</div>', unsafe_allow_html=True)
    st.radio("Model klasifikasi", ["Random Forest · Open vs Other Defect"], index=0)
    st.markdown('<div class="side-sec">✿ Segmentasi</div>', unsafe_allow_html=True)
    min_area = st.slider("Luas minimum cacat (piksel)", 1, 500, 8)
    merge = st.slider("Gabungkan potongan dekat (piksel)", 1, 25, 5)
    st.markdown('<div class="side-sec">✿ Tampilan</div>', unsafe_allow_html=True)
    label_on = st.toggle("Label pada gambar", value=True)
    st.markdown('<div class="note"><b>Cara pakai</b><br>1. Unggah gambar test dan template PCB bagus.<br>2. Periksa hasil segmentasi.<br>3. Lihat prediksi Open vs Other Defect.<br>4. Simpan hasil ke histori atau unduh laporan.</div>', unsafe_allow_html=True)
    st.markdown('<div class="note" style="text-align:center"><b>Prototipe indikatif</b><br>bukan sertifikasi alat</div>', unsafe_allow_html=True)

# ===================================================== HERO & SOURCE =====================================================
st.markdown('<div class="hero">%s</div>' % hero_svg(), unsafe_allow_html=True)
judul("Pilih atau unggah citra", "pasangan citra test (yang diperiksa) dan template (PCB bagus)")
col1, col2 = st.columns([1.05, 1], gap="large")
test = temp = None
nama = ""
with col1:
    f1 = st.file_uploader("PCB yang diperiksa (test)", type=["jpg", "jpeg", "png"])
    f2 = st.file_uploader("Template (PCB bagus)", type=["jpg", "jpeg", "png"])
    if f1 and f2:
        test = baca_upload(f1)
        temp = baca_upload(f2)
        nama = f1.name
    note("Dataset: <b>DeepPCB</b>. Citra disamakan ukurannya, lalu sisi terpanjang dibatasi 640 px sesuai Colab Tahap 10.")
with col2:
    if test is not None and temp is not None:
        a, b = st.columns(2)
        a.image(test, caption="Test · %s" % nama, use_container_width=True)
        b.image(temp, caption="Template PCB bagus", use_container_width=True)
    else:
        note("Unggah <b>dua</b> gambar (test + template) untuk mulai. 🌸")

if MODEL_ERROR:
    st.warning(MODEL_ERROR)
    st.info("File model yang diperlukan: models/pcb_classifier.pkl — hasil ekspor Google Colab Tahap 12.")
else:
    st.success("Random Forest siap · 8 fitur matematika · label 0 Other Defect / 1 Open")

# ===================================================== PROCESS =====================================================
hasil, P, tampil = [], None, None
if test is not None and temp is not None:
    P = proses(test, temp, min_area, merge)
    if M is not None and MODEL_ERROR is None:
        for i, box in enumerate(P["boxes"], 1):
            feat, prob, cls, label, conf = prediksi(test, temp, P["diff"], P["binary"], box)
            hasil.append(dict(no=i, box=box, label=label, jenis=LABELS[label],
                             conf=conf, prob=prob, cls=cls, fitur=feat))
    tampil = gambar_hasil(P["test"], hasil, label_on) if hasil else cv2.cvtColor(P["test"], cv2.COLOR_GRAY2RGB)

opens = [h for h in hasil if h["label"] == 1]
others = [h for h in hasil if h["label"] == 0]
steps = ["Unggah", "Resize & normalisasi", "Segmentasi", "Fitur bentuk", "Klasifikasi", "Visualisasi & laporan"]
on = 6 if P is not None else 0
st.markdown('<div class="flow">' + '<span class="ar">❀</span>'.join(
    '<span class="st%s"><i>%d</i>%s</span>' % (" on" if i < on else "", i+1, s)
    for i, s in enumerate(steps)) + '</div>', unsafe_allow_html=True)

if P is not None:
    conf = "%.1f%%" % (100*np.mean([h["conf"] for h in hasil])) if hasil else "–"
    st.markdown(
        '<div class="cameos">'
        '<div class="cameo"><div class="v">%d</div><div class="k">kandidat cacat</div></div>'
        '<div class="cameo alert"><div class="v">%d</div><div class="k">dugaan jalur putus</div></div>'
        '<div class="cameo"><div class="v">%s</div><div class="k">keyakinan rata-rata</div></div>'
        '<div class="cameo"><div class="v">8</div><div class="k">fitur model</div></div>'
        '</div>' % (len(P["boxes"]), len(opens), conf), unsafe_allow_html=True)

st.write("")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔍 Asli vs Proses", "✂ Lokasi Jalur Putus", "🎀 Hasil Prediksi",
    "∑ Matematika", "✦ Evaluasi Model", "💌 Histori & Laporan"
])

with tab1:
    if P is None:
        note("Unggah sepasang citra test + template untuk melihat tahapan proses.")
    else:
        judul("Citra asli vs hasil proses", "selisih → Gaussian → ambang Otsu → morfologi")
        heat = warnai(P["diff"] / (P["diff"].max() + 1e-9), CMAP_HEAT)
        a, b, c = st.columns(3)
        a.image(P["test"], caption="① Test grayscale", use_container_width=True)
        b.image(P["temp"], caption="② Template grayscale", use_container_width=True)
        c.image(P["diff"], caption="③ Absolute difference", use_container_width=True)
        d, e, f = st.columns(3)
        d.image(P["binary"], caption="④ Otsu threshold (mask fitur)", use_container_width=True)
        e.image(P["cleaned"], caption="⑤ Opening + closing", use_container_width=True)
        f.image(tampil, caption="⑥ Hasil kandidat + prediksi", use_container_width=True)
        st.caption("Threshold Otsu: %.0f · ukuran citra %d×%d px" % (P["t"], P["test"].shape[1], P["test"].shape[0]))

with tab2:
    if P is None:
        note("Belum ada gambar yang diuji 🌸")
    else:
        judul("Lokasi dugaan jalur putus", "kotak merah mawar menandai prediksi Open")
        if opens:
            st.markdown('<div class="open-hero"><div class="big">%d</div><div class="txt"><b>dugaan jalur putus</b> ditemukan. Other Defect bukan PCB normal.</div></div>' % len(opens), unsafe_allow_html=True)
        else:
            st.markdown('<div class="open-hero"><div class="big">0</div><div class="txt">Tidak ada kandidat yang diprediksi <b>Open</b> pada pemeriksaan ini.</div></div>', unsafe_allow_html=True)
        base = cv2.cvtColor(P["test"], cv2.COLOR_GRAY2RGB)
        for h in opens:
            x1,y1,x2,y2 = h["box"]
            cv2.rectangle(base, (x1,y1), (x2,y2), LABEL_COLORS[1], 3)
            cv2.drawMarker(base, ((x1+x2)//2,(y1+y2)//2), LABEL_COLORS[1], cv2.MARKER_CROSS, 16, 2)
        L, R = st.columns([1.25,1], gap="large")
        L.image(base, caption="Peta lokasi dugaan jalur putus", use_container_width=True)
        with R:
            if opens:
                dfo = pd.DataFrame([{
                    "#": h["no"], "pusat x": (h["box"][0]+h["box"][2])//2,
                    "pusat y": (h["box"][1]+h["box"][3])//2,
                    "lebar": h["box"][2]-h["box"][0], "tinggi": h["box"][3]-h["box"][1],
                    "keyakinan %": round(h["conf"]*100,1)
                } for h in opens])
                st.dataframe(dfo, use_container_width=True, hide_index=True)
                st.download_button("⬇ Koordinat jalur putus (CSV)", csv_bytes(dfo), "lokasi_jalur_putus.csv")
            else:
                note("Tidak ada prediksi Open. Periksa kembali pasangan template/test dan parameter segmentasi.")
            note("Koordinat piksel: titik (0, 0) berada di pojok kiri atas citra.")

with tab3:
    if P is None:
        note("Belum ada gambar yang diuji 🌸")
    elif MODEL_ERROR:
        note("Model belum sesuai. Ekspor ulang model dari Colab Tahap 12.")
    elif not hasil:
        note("Tidak ditemukan kandidat dengan luas minimum saat ini.")
    else:
        judul("Hasil prediksi per kandidat", "%d kandidat terklasifikasi Open atau Other Defect" % len(hasil))
        st.image(tampil, caption="Kandidat hasil segmentasi dan prediksi Random Forest", use_container_width=True)
        st.markdown(" ".join('<span class="chip c" style="--c:%s">%s × %d</span>' %
            (HEX["open"] if k == "Open" else HEX["short"], k, n)
            for k,n in Counter(h["jenis"] for h in hasil).most_common()), unsafe_allow_html=True)
        df_result = pd.DataFrame([{
            "No": h["no"], "Prediksi": h["jenis"], "Label": h["label"],
            "Confidence (%)": round(h["conf"]*100,1),
            "x1":h["box"][0],"y1":h["box"][1],"x2":h["box"][2],"y2":h["box"][3],
            **h["fitur"]
        } for h in hasil])
        st.dataframe(df_result, use_container_width=True, hide_index=True)
        st.caption("Open = indikasi jalur putus. Other Defect = cacat selain Open, bukan PCB normal.")
        cols = st.columns(2)
        for i,h in enumerate(hasil):
            with cols[i%2]:
                c1,c2=st.columns([1,2.3])
                c1.image(zoom(P["test"],h["box"]), use_container_width=True)
                c2.markdown(
                    '<div class="defect" style="--c:%s"><span class="bow">%s</span>'
                    '<div class="no">Kandidat #%d · (%d,%d)–(%d,%d)</div>'
                    '<div class="j">%s</div><div class="bar"><span style="width:%.0f%%"></span></div>'
                    '<div>keyakinan <b>%.1f%%</b> — <i>%s</i></div></div>' %
                    (HEX["open"] if h["label"]==1 else HEX["short"], bow_svg(34,22), h["no"],
                     *h["box"], h["jenis"], h["conf"]*100, h["conf"]*100,
                     "Indikasi jalur terputus." if h["label"]==1 else "Cacat selain Open; bukan PCB normal."),
                    unsafe_allow_html=True)
        if st.button("💌 Simpan pengujian ini ke histori"):
            new = pd.DataFrame([{
                "waktu": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "gambar": nama, "jumlah_kandidat": len(P["boxes"]),
                "jalur_putus": len(opens), "other_defect": len(others),
                "confidence_rata2_%": round(float(np.mean([h["conf"] for h in hasil]))*100,1)
            }])
            if os.path.exists(HIST):
                try: new = pd.concat([pd.read_csv(HIST), new], ignore_index=True)
                except Exception: pass
            new.to_csv(HIST, index=False)
            st.success("Tersimpan di histori ✦")

with tab4:
    judul("Dasar matematika tiap tahap", "mengikuti preprocessing dan fitur dari Colab")
    with st.expander("1. Selisih citra dan threshold Otsu", expanded=True):
        st.latex(r"D(x,y)=|T(x,y)-R(x,y)|")
        st.markdown("Citra test dan template diburamkan Gaussian, lalu selisih absolut dipisahkan menggunakan threshold Otsu.")
        if P is not None:
            st.image(P["diff"], caption="Absolute difference", use_container_width=True)
            st.image(P["binary"], caption="Mask Otsu", use_container_width=True)
    with st.expander("2. Morfologi"):
        st.latex(r"A\circ B=(A\ominus B)\oplus B")
        st.markdown("Opening mengurangi noise kecil, closing menyambungkan bagian mask yang terputus.")
        if P is not None: st.image(P["cleaned"], caption="Mask setelah opening + closing", use_container_width=True)
    with st.expander("3. Delapan fitur model"):
        st.dataframe(pd.DataFrame({"Fitur":FEATURE_COLUMNS}), use_container_width=True, hide_index=True)
        st.latex(r"\text{extent}=\frac{A}{A_{box}},\quad \text{pixel density}=\frac{A}{A_{box}}")
        st.caption("Pada definisi Colab saat ini, extent dan pixel_density dihitung dengan rumus yang sama.")
    with st.expander("4. Makna label"):
        st.markdown("**1 = Open** (jalur putus). **0 = Other Defect** (Short, Mousebite, Spur, Copper, Pin-hole). Other Defect bukan kelas PCB normal.")

with tab5:
    judul("Informasi model", "model Random Forest yang diekspor dari Google Colab Tahap 12")
    st.markdown('<div class="cameos" style="grid-template-columns:repeat(2,1fr)">'
                '<div class="cameo"><div class="v">8</div><div class="k">fitur input</div></div>'
                '<div class="cameo"><div class="v">2</div><div class="k">label keluaran</div></div></div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({"Fitur":FEATURE_COLUMNS}), use_container_width=True, hide_index=True)
    note("<b>Catatan evaluasi:</b> aplikasi tidak menampilkan angka akurasi palsu. Akurasi, precision, recall, dan F1 harus diambil dari hasil evaluasi Colab pada split uji.")
    if M is not None:
        st.write("Kelas yang tersimpan dalam model:", list(map(int, M.classes_)))

with tab6:
    judul("Histori pengujian & laporan")
    if hasil:
        dfh = pd.DataFrame([{
            "no":h["no"], "jenis":h["jenis"], "keyakinan_%":round(h["conf"]*100,1),
            "x1":h["box"][0],"y1":h["box"][1],"x2":h["box"][2],"y2":h["box"][3]
        } for h in hasil])
        st.download_button("⬇ Gambar hasil (PNG)", png_bytes(tampil), "hasil_deteksi.png", mime="image/png")
        st.download_button("⬇ Tabel cacat (CSV)", csv_bytes(dfh), "cacat_gambar_ini.csv")
    if os.path.exists(HIST):
        try:
            hist = pd.read_csv(HIST)
            st.dataframe(hist, use_container_width=True, hide_index=True)
            st.download_button("⬇ Unduh histori (CSV)", csv_bytes(hist), "histori_pengujian.csv")
            if st.button("🗑 Hapus histori"):
                os.remove(HIST)
                st.rerun()
        except Exception as exc:
            st.warning("Histori tidak dapat dibaca: %s" % exc)
    else:
        note("Belum ada histori. Lakukan pengujian lalu simpan hasilnya.")

st.markdown('<div class="footer"><div class="vine"></div>%s<div class="n">PCB Atelier</div>'
            '✦ Prototipe indikatif, bukan sertifikasi alat · Dataset DeepPCB ✦</div>' % flower_icon(40),
            unsafe_allow_html=True)
