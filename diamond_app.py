import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Berat Berlian", page_icon="💎", layout="centered")

MODEL_PATH = "model_diamonds_pipeline.pkl"
FITUR = ["x", "y", "z", "depth", "table"]

# Rentang data latih (persentil 0,5 sampai 99,5 dari dataset diamonds)
RENTANG_LATIH = {
    "x": (3.96, 8.51),
    "y": (3.99, 8.49),
    "z": (2.44, 5.25),
    "depth": (57.3, 66.5),
    "table": (53.0, 65.0),
}
RATA_RATA = {"x": 5.73, "y": 5.73, "z": 3.54, "depth": 61.75, "table": 57.46}


@st.cache_resource
def muat_model(path):
    """Memuat model sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


def kategori_berat(carat):
    if carat < 0.5:
        return "Kecil"
    elif carat < 1.0:
        return "Sedang"
    elif carat < 2.0:
        return "Besar"
    return "Sangat Besar"


# Memuat model dengan penanganan error
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("💎 Prediksi Berat Berlian")
st.write("Masukkan ukuran fisik berlian untuk memperoleh prediksi beratnya (carat).")

with st.expander("Informasi model"):
    st.markdown(
        "- **Algoritma:** Pipeline `StandardScaler` + `HistGradientBoostingRegressor` (regresi)\n"
        "- **Dataset:** diamonds (ggplot2/Rdatasets), 53.917 baris setelah pembersihan\n"
        "- **Target:** `carat` (berat berlian); **fitur:** x, y, z, depth, table\n"
        "- **Evaluasi (data uji 20%):** MAE 0,0089 · RMSE 0,0226 · R² 0,9977"
    )

# Input pengguna (5 input numerik)
x = st.number_input("x - panjang (mm)", 0.0, 12.0, 5.70, step=0.01)
y = st.number_input("y - lebar (mm)", 0.0, 12.0, 5.70, step=0.01)
z = st.number_input("z - kedalaman (mm)", 0.0, 8.0, 3.50, step=0.01)
depth = st.number_input("depth - kedalaman total (%)", 40.0, 80.0, 61.8, step=0.1)
table = st.number_input("table - lebar puncak (%)", 40.0, 100.0, 57.0, step=0.1)

if st.button("Prediksi Berat"):
    nilai = {"x": x, "y": y, "z": z, "depth": depth, "table": table}

    # Validasi input
    if x == 0 or y == 0 or z == 0:
        st.error("Ukuran x, y, dan z tidak boleh 0. Isi dengan ukuran berlian yang sebenarnya.")
    else:
        luar = [
            f for f, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai[f] <= atas
        ]
        if luar:
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih. "
                "Prediksi kurang reliable."
            )

        # Inferensi
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            hasil = max(hasil, 0.0)
            st.subheader("Hasil Prediksi")
            st.metric("Prediksi berat (carat)", f"{hasil:.2f}")
            st.success(f"Kategori ukuran: {kategori_berat(round(hasil, 2))}")

            # Visualisasi: ukuran input dibandingkan rata-rata dataset
            grafik = pd.DataFrame(
                {
                    "Input Anda": [x, y, z],
                    "Rata-rata dataset": [RATA_RATA["x"], RATA_RATA["y"], RATA_RATA["z"]],
                },
                index=["x (mm)", "y (mm)", "z (mm)"],
            )
            st.caption("Perbandingan ukuran input dengan rata-rata dataset")
            st.bar_chart(grafik, stack=False)

st.caption("Hasil merupakan estimasi model berdasarkan data latih, bukan pengukuran berat sebenarnya.")
