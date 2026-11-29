
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib
import gdown
import os
from pathlib import Path

from PIL import Image
from skimage import measure

# ==========================================
# KONFIGURASI DASHBOARD
# ==========================================

st.set_page_config(
    page_title="PCB Trace Detection",
    page_icon="🎀",
    layout="wide"
)

MODEL_ID = "1spsR0597awoMTM0bQJJKvIC3cDRNtHPr"
MODEL_PATH = "pcb_classifier.pkl"

FEATURE_COLUMNS = [
    "area",
    "perimeter",
    "aspect_ratio",
    "extent",
    "solidity",
    "mean_difference",
    "std_difference",
    "pixel_density"
]


# ==========================================
# DESAIN DASHBOARD
# ==========================================

st.markdown("""
<style>

/* ==========================================
   BACKGROUND DAN WARNA UTAMA
   ========================================== */

.stApp {
    background-color: #FCE7EF !important;
    color: #3B2118 !important;
}

/* Area konten utama */
[data-testid="stMain"] {
    background-color: #FCE7EF !important;
}

/* ==========================================
   SIDEBAR
   ========================================== */

[data-testid="stSidebar"] {
    background-color: #3B2118 !important;
}

/* Semua tulisan sidebar */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color: #FFFFFF !important;
}

/* Tulisan nama file upload */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    color: #FFFFFF !important;
}

/* ==========================================
   TULISAN KONTEN UTAMA
   ========================================== */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp p,
.stApp label,
.stApp [data-testid="stMarkdown"] {
    color: #3B2118 !important;
}

/* ==========================================
   METRIC / ANGKA HASIL
   ========================================== */

[data-testid="stMetric"] {
    background-color: #FFF5F8 !important;
    border: 1px solid #E8AFC5 !important;
    border-radius: 12px;
    padding: 12px;
}

/* Angka seperti 79.00, 0, 12 */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #3B2118 !important;
}

/* Label metric */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #3B2118 !important;
}

/* ==========================================
   HEADER DASHBOARD
   ========================================== */

.ribbon {
    background-color: #F8C8DC !important;
    border: 2px solid #111111;
    border-radius: 18px;
    padding: 18px;
    margin-bottom: 12px;
    color: #3B2118 !important;
    font-weight: bold;
}

/* ==========================================
   CARD CATATAN
   ========================================== */

.card {
    background-color: #FFF5F8 !important;
    border: 1px solid #E8AFC5;
    border-radius: 16px;
    padding: 18px;
    color: #3B2118 !important;
}

/* ==========================================
   BUTTON
   ========================================== */

.stButton > button {
    background-color: #3B2118 !important;
    color: #FFFFFF !important;
    border-radius: 12px;
    border: 2px solid #3B2118;
}

.stButton > button:hover {
    background-color: #5A3428 !important;
    color: #FFFFFF !important;
}

/* ==========================================
   TABEL HASIL
   ========================================== */

[data-testid="stDataFrame"] {
    background-color: #FFF5F8 !important;
}

/* ==========================================
   INFO DAN WARNING
   ========================================== */

[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DOWNLOAD MODEL DARI GOOGLE DRIVE
# ==========================================


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):

        gdown.download(
            id=MODEL_ID,
            output=MODEL_PATH,
            quiet=False
        )

    saved = joblib.load(MODEL_PATH)

    return saved["model"], saved["feature_columns"]


# ==========================================
# PREPROCESSING SESUAI NOTEBOOK
# ==========================================

def preprocess_pair(template, tested):

    a = cv2.cvtColor(
        np.array(template),
        cv2.COLOR_RGB2GRAY
    )

    b = cv2.cvtColor(
        np.array(tested),
        cv2.COLOR_RGB2GRAY
    )

    if a.shape != b.shape:
        b = cv2.resize(
            b,
            (a.shape[1], a.shape[0]),
            interpolation=cv2.INTER_AREA
        )

    h, w = a.shape
    scale = min(1.0, 640.0 / max(h, w))

    if scale < 1:
        nw = int(w * scale)
        nh = int(h * scale)

        a = cv2.resize(
            a, (nw, nh),
            interpolation=cv2.INTER_AREA
        )

        b = cv2.resize(
            b, (nw, nh),
            interpolation=cv2.INTER_AREA
        )

    a_blur = cv2.GaussianBlur(a, (5, 5), 0)
    b_blur = cv2.GaussianBlur(b, (5, 5), 0)

    diff = cv2.absdiff(a_blur, b_blur)

    threshold, binary = cv2.threshold(
        diff,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    opened = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel
    )

    return a, b, diff, binary, cleaned, threshold


# ==========================================
# EKSTRAKSI 8 FITUR
# ==========================================

def features_from_box(mask, diff, box):

    x1, y1, x2, y2 = box

    h, w = mask.shape

    x1 = max(0, min(int(x1), w - 1))
    x2 = max(x1 + 1, min(int(x2), w))

    y1 = max(0, min(int(y1), h - 1))
    y2 = max(y1 + 1, min(int(y2), h))

    roi = mask[y1:y2, x1:x2]
    droi = diff[y1:y2, x1:x2]

    contours, _ = cv2.findContours(
        roi,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    area = float(cv2.countNonZero(roi))

    perimeter = float(
        sum(
            cv2.arcLength(c, True)
            for c in contours
        )
    )

    box_area = float(
        max(1, (x2 - x1) * (y2 - y1))
    )

    if contours:
        cmax = max(
            contours,
            key=cv2.contourArea
        )

        hull = cv2.convexHull(cmax)

        hull_area = float(
            cv2.contourArea(hull)
        )

        solidity = (
            float(cv2.contourArea(cmax) / hull_area)
            if hull_area else 0.0
        )
    else:
        solidity = 0.0

    width = float(x2 - x1)
    height = float(y2 - y1)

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


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="ribbon">
🎀 PCB TRACE DETECTION 🎀
<br>
Mathematical Image Segmentation & Random Forest
</div>
""", unsafe_allow_html=True)

st.write(
    "Dashboard deteksi indikasi jalur PCB putus "
    "berdasarkan perbandingan citra template dan citra pengujian."
)

# ==========================================
# UPLOAD GAMBAR
# ==========================================

st.sidebar.header("Upload Citra PCB")

template_file = st.sidebar.file_uploader(
    "Upload Template PCB",
    type=["jpg", "jpeg", "png"],
    key="template"
)

tested_file = st.sidebar.file_uploader(
    "Upload PCB yang diuji",
    type=["jpg", "jpeg", "png"],
    key="tested"
)

# ==========================================
# PROSES DETEKSI
# ==========================================

if template_file and tested_file:

    template = Image.open(template_file).convert("RGB")
    tested = Image.open(tested_file).convert("RGB")

    st.subheader("1. Citra Input")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            template,
            caption="Template PCB",
            use_container_width=True
        )

    with col2:
        st.image(
            tested,
            caption="PCB yang diuji",
            use_container_width=True
        )

    with st.spinner("Memproses citra dan memuat model..."):

        a, b, diff, binary, cleaned, threshold = (
            preprocess_pair(template, tested)
        )

        model, feature_columns = load_model()

    # ======================================
    # VISUALISASI PROSES
    # ======================================

    st.subheader("2. Hasil Segmentasi")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(
            a,
            caption="Template Grayscale",
            use_container_width=True
        )

    with col2:
        st.image(
            diff,
            caption="Absolute Difference",
            use_container_width=True
        )

    with col3:
        st.image(
            binary,
            caption="Thresholding Otsu",
            use_container_width=True
        )

    st.image(
        cleaned,
        caption="Hasil Morfologi",
        use_container_width=True
    )

    st.metric(
        "Nilai Threshold Otsu",
        f"{threshold:.2f}"
    )

    # ======================================
    # DETEKSI KANDIDAT
    # ======================================

    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if w * h < 5:
            continue

        box = (x, y, x + w, y + h)

        features = features_from_box(
            binary,
            diff,
            box
        )

        candidates.append({
            "box": box,
            "features": features
        })

    # ======================================
    # PREDIKSI RANDOM FOREST
    # ======================================

    result_image = cv2.cvtColor(
        b.copy(),
        cv2.COLOR_GRAY2RGB
    )

    result_rows = []

    for item in candidates:

        features = item["features"]

        input_df = pd.DataFrame(
            [features],
            columns=feature_columns
        )

        prediction = int(
            model.predict(input_df)[0]
        )

        x1, y1, x2, y2 = item["box"]

        if prediction == 1:

            label = "OPEN"
            color = (255, 0, 0)

        else:

            label = "NON-OPEN"
            color = (0, 180, 0)

        cv2.rectangle(
            result_image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            result_image,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

        result_rows.append({
            "Prediction": label,
            **features
        })

    # ======================================
    # HASIL
    # ======================================

    st.subheader("3. Hasil Prediksi")

    st.image(
        result_image,
        caption="Lokasi kandidat hasil prediksi",
        use_container_width=True
    )

    if result_rows:

        result_df = pd.DataFrame(result_rows)

        open_count = int(
            (result_df["Prediction"] == "OPEN").sum()
        )

        non_open_count = int(
            (result_df["Prediction"] == "NON-OPEN").sum()
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Dugaan Open",
            open_count
        )

        col2.metric(
            "Non-Open",
            non_open_count
        )

        st.dataframe(
            result_df,
            use_container_width=True
        )

        csv = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Laporan CSV",
            data=csv,
            file_name="pcb_detection_report.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "Tidak ditemukan kandidat kerusakan "
            "dari hasil segmentasi."
        )

else:

    st.info(
        "Silakan upload template PCB dan "
        "gambar PCB yang ingin diperiksa."
    )

# ==========================================
# CATATAN
# ==========================================

st.markdown("""
<div class="card">
<b>Catatan validitas</b><br>
Dashboard ini merupakan prototipe indikatif.
Hasil prediksi bukan sertifikasi alat inspeksi PCB.
Kualitas deteksi dipengaruhi oleh kesesuaian
template, pencahayaan, posisi, dan kualitas citra.
</div>
""", unsafe_allow_html=True)
