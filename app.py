import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
import gdown

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Deteksi Penyakit Daun", page_icon="🍃", layout="wide")


# --- 2. FUNGSI DOWNLOAD MODEL (GOOGLE DRIVE) ---
def download_model_from_gdrive():
    model_path = "resnet_leaf_model.h5"
    # ID File Google Drive Anda (Sudah diperbaiki tanpa huruf tambahan)
    file_id = "1kojkspREBHRkEuIEpIF-BwWhO6YRafj7"
    url = f"https://drive.google.com/uc?id={file_id}"

    if not os.path.exists(model_path):
        with st.spinner(
            "Sedang mengunduh model dari Google Drive (± 200MB)... Harap tunggu sebentar."
        ):
            try:
                # Menggunakan fuzzy=True untuk menghindari masalah link Google Drive yang berubah
                gdown.download(url, model_path, quiet=False, fuzzy=True)
                st.success("Model berhasil diunduh!")
            except Exception as e:
                st.error(f"Gagal mengunduh model: {e}")
                st.info(
                    "Pastikan akses file di Google Drive sudah diset ke 'Anyone with the link'."
                )
                st.stop()


# Jalankan proses download sebelum yang lain
download_model_from_gdrive()


# --- 3. DEFINISI METRIK CUSTOM ---
# Wajib ada agar TensorFlow tidak error saat me-load model .h5 Anda
def dice_coef(y_true, y_pred):
    return 0


def iou_score(y_true, y_pred):
    return 0


def pixel_accuracy(y_true, y_pred):
    return 0


# --- 4. LOAD MODEL DENGAN CACHE ---
@st.cache_resource
def load_trained_model():
    model_path = "resnet_leaf_model.h5"
    custom_objects = {
        "dice_coef": dice_coef,
        "iou_score": iou_score,
        "pixel_accuracy": pixel_accuracy,
        "pixel_acc": pixel_accuracy,  # Alias jika diperlukan
    }
    try:
        return tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    except Exception as e:
        st.error(f"Error memuat model: {e}")
        return None


model = load_trained_model()


# --- 5. FUNGSI PREPROCESSING ---
def preprocess_image(image_pil):
    image_pil = image_pil.convert("RGB")
    img_array = np.array(image_pil)
    # Resize sesuai input model Anda (256x256)
    img_resized = cv2.resize(img_array, (256, 256))
    img_norm = img_resized.astype("float32") / 255.0
    img_input = np.expand_dims(img_norm, axis=0)
    return img_array, img_input


# --- 6. TAMPILAN ANTARMUKA (GUI) ---
st.title("🍃 Deteksi Penyakit Daun")
st.markdown(
    "Aplikasi berbasis **ResNet50-UNet** untuk segmentasi area penyakit pada daun."
)

# Sidebar untuk Input
with st.sidebar:
    st.header("⚙️ Pengaturan")
    uploaded_file = st.file_uploader("Upload Gambar Daun", type=["jpg", "jpeg", "png"])
    st.divider()
    threshold = st.slider("Ambang Batas (Threshold)", 0.1, 0.9, 0.5, 0.05)
    st.caption("Semakin kecil nilai, semakin sensitif deteksi area.")

# Logika Utama Aplikasi
if uploaded_file is not None:
    if model is not None:
        image_pil = Image.open(uploaded_file)
        original_img, input_tensor = preprocess_image(image_pil)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📸 Gambar Asli")
            st.image(original_img, use_container_width=True)

        with col2:
            st.subheader("🔍 Hasil Deteksi")
            with st.spinner("Menganalisis gambar..."):
                # Prediksi menggunakan model
                pred_raw = model.predict(input_tensor)[0]

                # Konversi hasil prediksi menjadi mask biner berdasarkan threshold
                mask_uint8 = (pred_raw > threshold).astype(np.uint8) * 255

                # Resize mask ke ukuran gambar asli
                mask_resized = cv2.resize(
                    mask_uint8, (original_img.shape[1], original_img.shape[0])
                )

                # Membuat overlay warna merah pada area yang terdeteksi
                overlay = original_img.copy()
                overlay[mask_resized > 0] = [255, 0, 0]  # Merah (RGB)

                # Gabungkan gambar asli dengan overlay
                final_view = cv2.addWeighted(original_img, 0.7, overlay, 0.3, 0)

                st.image(
                    final_view,
                    caption="Area Penyakit Ditandai Merah",
                    use_container_width=True,
                )
    else:
        st.error("Model tidak tersedia. Pastikan proses download berhasil.")
else:
    st.info(
        "👋 Selamat datang! Silakan unggah gambar daun pada sidebar untuk memulai deteksi."
    )
