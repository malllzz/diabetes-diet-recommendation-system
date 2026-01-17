import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
from sklearn.metrics. pairwise import euclidean_distances

# App Configuration
st. set_page_config(
    page_title="Diabetes Diet Assistant",
    page_icon="🥗",
    layout="wide"
)

# Load Resources
@st.cache_resource
def load_resources():
    base_path = 'models/'
    
    rf_model = joblib.load(os. path.join(base_path, 'rf_model.pkl'))
    kmeans_model = joblib.load(os. path.join(base_path, 'kmeans_model.pkl'))
    scaler_rf = joblib.load(os.path.join(base_path, 'scaler_rf.pkl'))
    scaler_kmeans = joblib.load(os.path.join(base_path, 'scaler_kmeans.pkl'))
    df = pd.read_csv('data/dataset_with_clusters.csv')
    
    return rf_model, kmeans_model, scaler_rf, scaler_kmeans, df

try:
    rf_model, kmeans_model, scaler_rf, scaler_kmeans, df = load_resources()
    resources_loaded = True
except Exception as e: 
    st.error(f"Gagal memuat model: {e}")
    st.warning("Pastikan Anda sudah menjalankan training model sebelumnya.")
    resources_loaded = False

# Logic Functions
def get_recommendations_db(nama_makanan_input):
    item = df[df['Nama Makanan']. str.lower() == nama_makanan_input.lower()]
    if item.empty:
        return None, None, None
    
    input_features = item[['Kalori', 'Protein', 'Lemak', 'Karbohidrat', 'Serat']].values
    nutrisi_info = item[['Kalori', 'Protein', 'Lemak', 'Karbohidrat', 'Serat']].iloc[0]
    kategori_hasil = item['Kategori'].iloc[0] 

    candidates = df[
        (df['Kategori'] == 0) & 
        (df['Nama Makanan'].str. lower() != nama_makanan_input.lower())
    ].copy()
    
    if candidates.empty:
        return kategori_hasil, nutrisi_info, pd.DataFrame()
        
    candidate_features = candidates[['Kalori', 'Protein', 'Lemak', 'Karbohidrat', 'Serat']]. values
    distances = euclidean_distances(input_features, candidate_features)
    candidates['Distance'] = distances[0]

    recommendations = candidates.sort_values(by='Distance', ascending=True).head(10).sample(5)
    
    return kategori_hasil, nutrisi_info, recommendations

def predict_manual(kalori, protein, lemak, karbo, serat):
    input_data = pd.DataFrame([[kalori, protein, lemak, karbo, serat]], 
                              columns=['Kalori', 'Protein', 'Lemak', 'Karbohidrat', 'Serat'])
    input_scaled = scaler_rf.transform(input_data)
    return rf_model. predict(input_scaled)[0]

def get_manual_recommendations(kal, pro, lem, kar, ser):
    weights = np.array([1.0, 1.0, 1.0, 3.0, 1.0]) 
    
    input_features = np.array([[kal, pro, lem, kar, ser]])
    
    candidates = df[df['Kategori'] == 0].copy()
    if candidates.empty:
        return pd.DataFrame()
    
    candidate_features = candidates[['Kalori', 'Protein', 'Lemak', 'Karbohidrat', 'Serat']].values

    weighted_diff = (input_features - candidate_features) * np.sqrt(weights)
    distances = np.sqrt(np.sum(weighted_diff**2, axis=1))
    
    candidates['Distance'] = distances

    recommendations = candidates.sort_values(by='Distance', ascending=True).head(15).sample(5)
    recommendations = recommendations.sort_values(by='Distance', ascending=True)
    
    return recommendations

# User Interface
if resources_loaded:
    with st.sidebar:
        st. header("Menu Navigasi")
        mode = st.radio("Metode Input:", ("🔍 Cari di Database", "📝 Input Manual"), key="nav_mode")
        st.write("---")
        
        st. header("Tentang Aplikasi")
        st.info(
            """
            **Sistem Rekomendasi Makanan untuk Pasien Diabetes Mellitus Tipe 2**
            
            Menggunakan metode **Machine Learning**:
            1. **Random Forest**:  Mengklasifikasikan risiko makanan.
            2. **K-Means**: Memberikan rekomendasi makanan pengganti berdasarkan kemiripan nutrisi.
            """
        )
        st.write("---")
        
        st.header("Informasi")
        st.warning(
            """
            Sistem ini adalah **alat bantu** untuk memudahkan penderita diabetes mellitus tipe 2 
            dalam memilih makanan yang aman dikonsumsi secara instan dan praktis.
            
            **Penting untuk diketahui:**
            - Hasil yang ditampilkan bersifat **prediksi** berdasarkan model machine learning
            - Sistem ini **tidak menggantikan** konsultasi langsung dengan ahli gizi atau dokter
            - Untuk pengelolaan diabetes yang optimal, tetap konsultasikan pola makan Anda dengan tenaga medis profesional
            """
        )
        st.write("---")
        
        st.caption(f"Dataset:  {len(df)} Data Makanan")
        st.caption("Malik Aziz Ramadhan - 2211102059")

    st.title("🥗 Diabetes Diet Assistant")
    st.write("Sistem rekomendasi makanan untuk pasien diabetes mellitus tipe 2 berbasis Indeks Glikemiks dan Nutrisi.")
    st.divider()

    if mode == "🔍 Cari di Database":
        col1, col2 = st.columns([1, 2])
        with col1:
            nama = st.selectbox("Pilih Makanan:", sorted(df['Nama Makanan'].unique()))
            cek = st.button("Analisis", type="primary")
            
            st.markdown("---")
            st.caption("Makanan tidak ditemukan? ")
            
            def pindah_ke_manual():
                st.session_state.nav_mode = "📝 Input Manual"
            
            st.button("Input Nutrisi Manual", on_click=pindah_ke_manual)

        if cek:
            kategori, nutrisi, rekomen = get_recommendations_db(nama)
            with col2:
                st.subheader(f"Hasil Analisis:  {nama}")
                
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Kalori", f"{nutrisi['Kalori']}kkal")
                c2.metric("Karbo", f"{nutrisi['Karbohidrat']}g")
                c3.metric("Protein", f"{nutrisi['Protein']}g")
                c4.metric("Lemak", f"{nutrisi['Lemak']}g")
                c5.metric("Serat", f"{nutrisi['Serat']}g")
                
                st.divider()
                if kategori == 0:
                    st.success("✅ **AMAN**")
                    st.write("Makanan ini memiliki indeks glikemik rendah/nutrisi seimbang.  **Anda boleh mengonsumsinya** sebagai bagian dari menu harian yang sehat.")
                elif kategori == 1:
                    st.warning("⚠️ **PERLU DIBATASI**")
                    st.write("Makanan ini memiliki dampak **sedang** terhadap gula darah. **Perlu kontrol porsi saat mengonsumsi**, jangan dimakan berlebihan.")
                else:
                    st.error("⛔ **BERISIKO**")
                    st.write("Makanan ini berisiko memicu kenaikan gula darah signifikan. **Sebaiknya hindari mengonsumsinya**.")

                if kategori != 0 and not rekomen.empty:
                    st.divider()
                    st.subheader("💡 Rekomendasi Alternatif Lebih Aman")
                    st.caption("Berikut adalah makanan dengan nutrisi paling mirip namun lebih aman:")
                    st.caption("*(Catatan: Informasi nilai gizi berdasarkan sajian per 100 gram)*")
                    
                    for _, row in rekomen.iterrows():
                        with st. container():
                            st.markdown(f"#### 🥗 {row['Nama Makanan']}")
                            
                            kc1, kc2, kc3, kc4, kc5 = st. columns(5)
                            kc1.write(f"🔥 Kalori:**{row['Kalori']}**kkal")
                            kc2.write(f"🌾 Karbohidrat: **{row['Karbohidrat']}**g")
                            kc3.write(f"🥩 Protein: **{row['Protein']}**g")
                            kc4.write(f"🧀 Lemak:  **{row['Lemak']}**g")
                            kc5.write(f"🥬 Serat: **{row['Serat']}**g")

                            similarity_score = np.exp(-row['Distance'] / 150)
                            st. progress(similarity_score, text=f"Tingkat Kemiripan Nutrisi: {int(similarity_score*100)}%")
                            st.markdown("---")

    elif mode == "📝 Input Manual": 
        st.subheader("Cek Nutrisi Mandiri")
        with st.form("manual_form"):
            nama_manual = st.text_input("Nama Makanan (Opsional)", placeholder="Contoh: Martabak Manis")
            
            st.write("Masukkan Data Nutrisi:")
            c1, c2, c3 = st.columns(3)
            kal = c1.number_input("Kalori (kkal)", min_value=0.0)
            pro = c2.number_input("Protein (g)", min_value=0.0)
            lem = c3.number_input("Lemak (g)", min_value=0.0)
            kar = c1.number_input("Karbohidrat (g)", min_value=0.0)
            ser = c2.number_input("Serat (g)", min_value=0.0)
            submit = st.form_submit_button("Prediksi Risiko", type="primary")

        if submit:
            hasil = predict_manual(kal, pro, lem, kar, ser)
            display_name = nama_manual if nama_manual. strip() != "" else "Makanan Inputan"
            
            st.write("---")
            st.subheader(f"Hasil Analisis: {display_name}")
            
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Kalori", f"{kal}kkal")
            d2.metric("Karbo", f"{kar}g")
            d3.metric("Protein", f"{pro}g")
            d4.metric("Lemak", f"{lem}g")
            d5.metric("Serat", f"{ser}g")
            
            st.divider()
            
            if hasil == 0:
                st.success("✅ **PREDIKSI:  AMAN**")
                st.write("Berdasarkan komposisi nutrisinya, makanan ini **aman untuk dikonsumsi**.")
            elif hasil == 1:
                st.warning("⚠️ **PREDIKSI:  PERLU DIBATASI**")
                st.write("Komposisi nutrisi makanan ini berada di ambang batas.  **Mohon batasi porsinya, jangan dikonsumsi berlebihan**.")
            else:
                st. error("⛔ **PREDIKSI: BERISIKO**")
                st.write("Hati-hati!  Berdasarkan komposisi nutrisi, makanan ini **berisiko** bagi kondisi Diabetes Mellitus Tipe 2. Hindari mengonsumsinya.")

            if hasil != 0:
                rekomen_manual = get_manual_recommendations(kal, pro, lem, kar, ser)
                
                if not rekomen_manual.empty:
                    st.divider()
                    st.subheader("💡 Rekomendasi Alternatif Lebih Aman")
                    st. caption("Sistem mencarikan makanan di database yang nutrisinya mirip dengan input Anda, namun kategori AMAN:")
                    st.caption("*(Catatan: Informasi nilai gizi berdasarkan sajian per 100 gram)*")
                    
                    for _, row in rekomen_manual.iterrows():
                        with st. container():
                            st.markdown(f"#### 🥗 {row['Nama Makanan']}")
                            
                            kc1, kc2, kc3, kc4, kc5 = st. columns(5)
                            kc1.write(f"🔥 Kalori:**{row['Kalori']}**kkal")
                            kc2.write(f"🌾 Karbohidrat: **{row['Karbohidrat']}**g")
                            kc3.write(f"🥩 Protein: **{row['Protein']}**g")
                            kc4.write(f"🧀 Lemak:  **{row['Lemak']}**g")
                            kc5.write(f"🥬 Serat: **{row['Serat']}**g")

                            similarity_score = np.exp(-row['Distance'] / 150)
                            st. progress(similarity_score, text=f"Tingkat Kemiripan Nutrisi: {int(similarity_score*100)}%")
                            st.markdown("---")