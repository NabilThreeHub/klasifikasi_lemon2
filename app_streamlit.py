import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_klasifikasi_lemon.joblib")

st.set_page_config(
	page_title="Klasifikasi Lemon",
	page_icon=":lemon:"
)

st.title(":lemon: Klasifikasi Lemon")
st.markdown("Aplikasi machine learning untuk klasifikasi lemon Grade A, Grade B, Reject")

diameter = st.slider("Diameter", 45.5, 56.0, 69.0)
berat = st.slider("Berat", 70.0, 145.0, 103.0)
tebal_kulit = st.slider("Tebal Kulit", 3.8, 6.0, 4.2)
kadar_gula = st.slider("Kadar Gula", 6.7 , 8.6, 7.9)
asal_daerah = st.pills("Asal Daerah", ["California", "Malang", "Medan"], default="California")
warna = st.pills("Warna", ["Hijau pekat","Kuning kehijauan","Kuning cerah"], default="Hijau pekat")
musim_panen = st.pills("Musim Panen", ["Awal","Puncak", "Akhir"], default="Akhir")

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[diameter,berat, tebal_kulit,kadar_gula,asal_daerah,musim_panen,warna]],
                         columns = ["diameter","berat", "tebal_kulit", "kadar_gula", "asal_daerah", "musim_panen", "warna"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba (data_baru))[0]
	st.success(f"Prediksi {prediksi} dengan keyakinan {presentase*100:.2f}%")
	st.balloons()

st.divider()
st.caption("Dibuat dengan :lemon: oleh *Nabil Auffa AL Bara*")