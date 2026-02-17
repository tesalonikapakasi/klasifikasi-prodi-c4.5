import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import plotly.express as px
import joblib
import os

# Konfigurasi halaman
st.set_page_config(
    page_title="Sistem Rekomendasi Prodi - UNIKA",
    page_icon="🎓",
    layout="wide"
)

# CSS Custom
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E3A8A;
        text-align: center;
        padding: 1rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        font-size: 1.1rem;
        font-weight: bold;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Class Classifier
class ProdiClassifier:
    def __init__(self):
        self.model = None
        
    def load_or_train_model(self, df, target_column='Program_Studi'):
        model_path = 'models/model_decision_tree_c45.pkl'
        
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            st.success("✓ Model berhasil dimuat!")
        else:
            X = df.drop(columns=[target_column])
            y = df[target_column]
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            self.model = DecisionTreeClassifier(
                criterion='entropy',
                max_depth=10,
                random_state=42
            )
            
            with st.spinner('Training model...'):
                self.model.fit(X_train, y_train)
            
            os.makedirs('models', exist_ok=True)
            joblib.dump(self.model, model_path)
            st.success("✓ Model berhasil ditraining!")
            
        return self.model
    
    def predict_single(self, input_data):
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data
            
        proba = self.model.predict_proba(input_df)[0]
        top_3_idx = np.argsort(proba)[-3:][::-1]
        
        recommendations = []
        for i, idx in enumerate(top_3_idx, 1):
            recommendations.append({
                'rank': i,
                'prodi': self.model.classes_[idx],
                'confidence': proba[idx] * 100,
                'probability': proba[idx]
            })
        
        return recommendations
    
    def evaluate_model(self, df, target_column='Program_Studi'):
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        y_pred = self.model.predict(X_test)
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'y_test': y_test,
            'y_pred': y_pred
        }
        
        return results

# Initialize session state
if 'classifier' not in st.session_state:
    st.session_state.classifier = ProdiClassifier()
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

# Sidebar
st.sidebar.title("🎓 Menu Navigasi")
menu = st.sidebar.radio(
    "Pilih Menu:",
    ["🏠 Home", "📊 Dataset & Training", "🔮 Prediksi Mahasiswa", "📈 Evaluasi Model"]
)

st.sidebar.markdown("---")
st.sidebar.info("""
**Algoritma:** Decision Tree C4.5  
**Dataset:** Kuesioner Mahasiswa  
**Jumlah Prodi:** 13 Program Studi  
**Atribut:** 27 atribut input
""")

# MENU HOME
if menu == "🏠 Home":
    st.markdown('<p class="main-header">🎓 Sistem Rekomendasi Program Studi</p>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #4B5563;">Universitas Katolik De La Salle Manado</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("🤖 **Algoritma**\n\nDecision Tree C4.5")
    with col2:
        st.info("📊 **Dataset**\n\nKuesioner Mahasiswa S1")
    with col3:
        st.info("🎯 **Target**\n\n13 Program Studi")
    
    st.markdown("---")
    
    st.header("📋 Fitur Sistem")
    st.write("✨ Upload Dataset CSV")
    st.write("🤖 Training Model Decision Tree C4.5")
    st.write("🔮 Prediksi Real-time")
    st.write("📊 Visualisasi Lengkap")
    st.write("📈 Evaluasi Model (Accuracy, Precision, Recall, F1)")
    
    st.markdown("---")
    
    st.header("🎓 13 Program Studi UNIKA")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("1. Teknik Informatika")
        st.write("2. Teknik Industri")
        st.write("3. Teknik Elektro")
        st.write("4. Teknik Sipil")
        st.write("5. Manajemen")
        st.write("6. Akuntansi")
        st.write("7. Ilmu Hukum")
    
    with col2:
        st.write("8. Ilmu Keperawatan")
        st.write("9. Fisioterapi")
        st.write("10. Profesi Ners")
        st.write("11. Agribisnis")
        st.write("12. PGSD")
        st.write("13. Hospitality dan Pariwisata")
    
    st.info("👈 **Mulai dengan upload dataset di menu 'Dataset & Training'**")

# MENU DATASET & TRAINING
elif menu == "📊 Dataset & Training":
    st.title("📊 Dataset & Training Model")
    
    tab1, tab2, tab3 = st.tabs(["📤 Upload Dataset", "👀 Preview Data", "🤖 Training Model"])
    
    with tab1:
        st.header("Upload Dataset CSV")
        
        uploaded_file = st.file_uploader("Pilih file CSV", type=['csv'])
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.session_state.dataset = df
            st.success(f"✓ Dataset berhasil dimuat: {len(df)} records, {len(df.columns)} kolom")
            st.dataframe(df.head())
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                st.metric("Jumlah Kolom", len(df.columns))
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
            with col4:
                st.metric("Duplikasi", df.duplicated().sum())
        else:
            st.info("Belum ada dataset. Klik tombol di bawah untuk generate sample data.")
            
            if st.button("🎲 Generate Sample Data untuk Testing"):
                n_samples = 100
                np.random.seed(42)
                
                sample_data = {
                    'Nilai_Rata_Rata': np.random.randint(1, 5, n_samples),
                    'Minat_Teknologi': np.random.randint(1, 6, n_samples),
                    'Minat_Logika': np.random.randint(1, 6, n_samples),
                    'Minat_Industri': np.random.randint(1, 6, n_samples),
                    'Minat_Kelistrikan': np.random.randint(1, 6, n_samples),
                    'Minat_Sipil': np.random.randint(1, 6, n_samples),
                    'Minat_Bisnis': np.random.randint(1, 6, n_samples),
                    'Minat_Akuntansi': np.random.randint(1, 6, n_samples),
                    'Minat_Hukum': np.random.randint(1, 6, n_samples),
                    'Minat_Kesehatan': np.random.randint(1, 6, n_samples),
                    'Minat_Keperawatan': np.random.randint(1, 6, n_samples),
                    'Minat_Pendidikan': np.random.randint(1, 6, n_samples),
                    'Minat_Pariwisata': np.random.randint(1, 6, n_samples),
                    'Minat_Agribisnis': np.random.randint(1, 6, n_samples),
                    'Skill_Logika': np.random.randint(1, 6, n_samples),
                    'Skill_Komputer': np.random.randint(1, 6, n_samples),
                    'Skill_Numerik': np.random.randint(1, 6, n_samples),
                    'Skill_Komunikasi': np.random.randint(1, 6, n_samples),
                    'Skill_Teamwork': np.random.randint(1, 6, n_samples),
                    'Skill_Pelayanan': np.random.randint(1, 6, n_samples),
                    'Pengalaman_Organisasi': np.random.randint(0, 2, n_samples),
                    'Pengalaman_Lomba': np.random.randint(0, 2, n_samples),
                    'Pengalaman_Sosial': np.random.randint(0, 2, n_samples),
                    'Kesesuaian_Prodi': np.random.randint(1, 6, n_samples),
                    'Keyakinan_Berprestasi': np.random.randint(1, 6, n_samples),
                    'Kenyamanan_Lingkungan': np.random.randint(1, 6, n_samples),
                    'Program_Studi': np.random.choice([
                        'Teknik Informatika', 'Teknik Industri', 'Teknik Elektro',
                        'Teknik Sipil', 'Manajemen', 'Akuntansi', 'Ilmu Hukum',
                        'Ilmu Keperawatan', 'Fisioterapi', 'Profesi Ners',
                        'Agribisnis', 'PGSD', 'Hospitality dan Pariwisata'
                    ], n_samples)
                }
                
                df = pd.DataFrame(sample_data)
                st.session_state.dataset = df
                st.success(f"✓ Sample dataset dibuat: {len(df)} records")
                st.rerun()
    
    with tab2:
        st.header("👀 Preview Dataset")
        
        if st.session_state.dataset is not None:
            df = st.session_state.dataset
            
            st.subheader("📊 Statistik Dataset")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Records", len(df))
            with col2:
                st.metric("Features", len(df.columns) - 1)
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
            with col4:
                st.metric("Program Studi", df['Program_Studi'].nunique())
            
            st.subheader("📋 Data Table")
            st.dataframe(df, use_container_width=True)
            
            st.subheader("📊 Distribusi Program Studi")
            prodi_counts = df['Program_Studi'].value_counts()
            fig = px.bar(x=prodi_counts.index, y=prodi_counts.values,
                        labels={'x': 'Program Studi', 'y': 'Jumlah Mahasiswa'},
                        title='Distribusi Mahasiswa per Program Studi')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ Dataset belum diupload.")
    
    with tab3:
        st.header("🤖 Training Model")
        
        if st.session_state.dataset is not None:
            st.info("📌 Dataset siap untuk training")
            
            st.markdown("""
            **Parameter Training:**
            - Algoritma: Decision Tree C4.5
            - Criterion: Entropy (Information Gain)
            - Max Depth: 5
            - Train/Test Split: 80/20
            - Random State: 42
            """)
            
            if st.button("🚀 Mulai Training", type="primary"):
                df = st.session_state.dataset
                st.session_state.classifier.load_or_train_model(df)
                st.session_state.model_trained = True
                
                results = st.session_state.classifier.evaluate_model(df)
                
                st.markdown("---")
                st.subheader("📊 Hasil Evaluasi Model")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.2%}")
                with col2:
                    st.metric("Precision", f"{results['precision']:.2%}")
                with col3:
                    st.metric("Recall", f"{results['recall']:.2%}")
                with col4:
                    st.metric("F1-Score", f"{results['f1_score']:.2%}")
                
                st.balloons()
        else:
            st.warning("⚠️ Dataset belum ada. Upload atau generate dataset dulu!")

# MENU PREDIKSI
elif menu == "🔮 Prediksi Mahasiswa":
    st.title("🔮 Prediksi Rekomendasi Program Studi")
    
    if not st.session_state.model_trained:
        st.warning("⚠️ Model belum ditraining. Silakan training model dulu di menu 'Dataset & Training'!")
    else:
        st.success("✓ Model siap digunakan untuk prediksi")
        
        st.markdown("---")
        st.header("📝 Input Data Mahasiswa")
        
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📚 Data Akademik")
                nilai = st.selectbox("Nilai Rata-rata SMA", 
                                    [1, 2, 3, 4],
                                    format_func=lambda x: {1: "0-69", 2: "70-79", 3: "80-89", 4: "90-100"}[x])
                
                st.subheader("🎯 Minat Bidang Studi")
                minat_teknologi = st.slider("Minat Teknologi & Pemrograman", 1, 5, 3)
                minat_logika = st.slider("Minat Logika & Matematis", 1, 5, 3)
                minat_industri = st.slider("Minat Industri & Proses", 1, 5, 3)
                minat_kelistrikan = st.slider("Minat Kelistrikan", 1, 5, 3)
                minat_sipil = st.slider("Minat Teknik Sipil", 1, 5, 3)
                minat_bisnis = st.slider("Minat Bisnis & Manajemen", 1, 5, 3)
                minat_akuntansi = st.slider("Minat Akuntansi & Keuangan", 1, 5, 3)
                minat_hukum = st.slider("Minat Hukum", 1, 5, 3)
                minat_kesehatan = st.slider("Minat Kesehatan", 1, 5, 3)
                minat_keperawatan = st.slider("Minat Keperawatan", 1, 5, 3)
                minat_pendidikan = st.slider("Minat Pendidikan", 1, 5, 3)
                minat_pariwisata = st.slider("Minat Pariwisata", 1, 5, 3)
                minat_agribisnis = st.slider("Minat Agribisnis", 1, 5, 3)
            
            with col2:
                st.subheader("💪 Kemampuan & Skill")
                skill_logika = st.slider("Kemampuan Logika & Analitis", 1, 5, 3)
                skill_komputer = st.slider("Kemampuan Komputer", 1, 5, 3)
                skill_numerik = st.slider("Kemampuan Numerik & Data", 1, 5, 3)
                skill_komunikasi = st.slider("Kemampuan Komunikasi", 1, 5, 3)
                skill_teamwork = st.slider("Kemampuan Teamwork", 1, 5, 3)
                skill_pelayanan = st.slider("Kemampuan Pelayanan", 1, 5, 3)
                
                st.subheader("📜 Pengalaman")
                pengalaman_org = st.checkbox("Pengalaman Organisasi")
                pengalaman_lomba = st.checkbox("Pengalaman Lomba Akademik")
                pengalaman_sosial = st.checkbox("Pengalaman Sosial/Pelayanan")
                
                st.subheader("🎓 Persepsi Prodi Saat Ini")
                kesesuaian = st.slider("Kesesuaian dengan prodi saat ini", 1, 5, 3)
                keyakinan = st.slider("Keyakinan dapat berprestasi", 1, 5, 3)
                kenyamanan = st.slider("Kenyamanan lingkungan prodi", 1, 5, 3)
            
            submitted = st.form_submit_button("🔮 Dapatkan Rekomendasi", type="primary")
            
            if submitted:
                input_data = {
                    'Nilai_Rata_Rata': nilai,
                    'Minat_Teknologi': minat_teknologi,
                    'Minat_Logika': minat_logika,
                    'Minat_Industri': minat_industri,
                    'Minat_Kelistrikan': minat_kelistrikan,
                    'Minat_Sipil': minat_sipil,
                    'Minat_Bisnis': minat_bisnis,
                    'Minat_Akuntansi': minat_akuntansi,
                    'Minat_Hukum': minat_hukum,
                    'Minat_Kesehatan': minat_kesehatan,
                    'Minat_Keperawatan': minat_keperawatan,
                    'Minat_Pendidikan': minat_pendidikan,
                    'Minat_Pariwisata': minat_pariwisata,
                    'Minat_Agribisnis': minat_agribisnis,
                    'Skill_Logika': skill_logika,
                    'Skill_Komputer': skill_komputer,
                    'Skill_Numerik': skill_numerik,
                    'Skill_Komunikasi': skill_komunikasi,
                    'Skill_Teamwork': skill_teamwork,
                    'Skill_Pelayanan': skill_pelayanan,
                    'Pengalaman_Organisasi': int(pengalaman_org),
                    'Pengalaman_Lomba': int(pengalaman_lomba),
                    'Pengalaman_Sosial': int(pengalaman_sosial),
                    'Kesesuaian_Prodi': kesesuaian,
                    'Keyakinan_Berprestasi': keyakinan,
                    'Kenyamanan_Lingkungan': kenyamanan
                }
                
                recommendations = st.session_state.classifier.predict_single(input_data)
                
                st.markdown("---")
                st.header("🎯 Hasil Rekomendasi Program Studi")
                
                for rec in recommendations:
                    if rec['rank'] == 1:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                    color: white; padding: 2rem; border-radius: 1rem; margin: 1rem 0;">
                            <h2>🥇 Rekomendasi #{rec['rank']}: {rec['prodi']}</h2>
                            <h3>Confidence: {rec['confidence']:.2f}%</h3>
                        </div>
                        """, unsafe_allow_html=True)
                        st.progress(rec['confidence'] / 100)
                    elif rec['rank'] == 2:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%); 
                                    color: white; padding: 1.5rem; border-radius: 1rem; margin: 1rem 0;">
                            <h3>🥈 Rekomendasi #{rec['rank']}: {rec['prodi']}</h3>
                            <p>Confidence: {rec['confidence']:.2f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.progress(rec['confidence'] / 100)
                    else:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #6B7280 0%, #4B5563 100%); 
                                    color: white; padding: 1.5rem; border-radius: 1rem; margin: 1rem 0;">
                            <h3>🥉 Rekomendasi #{rec['rank']}: {rec['prodi']}</h3>
                            <p>Confidence: {rec['confidence']:.2f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.progress(rec['confidence'] / 100)
                
                st.info("💡 **Catatan:** Rekomendasi ini berdasarkan algoritma Decision Tree C4.5. Sebaiknya dikombinasikan dengan konsultasi akademik.")

# MENU EVALUASI
elif menu == "📈 Evaluasi Model":
    st.title("📈 Evaluasi Model Decision Tree C4.5")
    
    if not st.session_state.model_trained or st.session_state.dataset is None:
        st.warning("⚠️ Model belum ditraining atau dataset belum ada")
    else:
        df = st.session_state.dataset
        results = st.session_state.classifier.evaluate_model(df)
        
        st.header("📊 Metrik Evaluasi")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{results['accuracy']:.2%}")
        with col2:
            st.metric("Precision", f"{results['precision']:.2%}")
        with col3:
            st.metric("Recall", f"{results['recall']:.2%}")
        with col4:
            st.metric("F1-Score", f"{results['f1_score']:.2%}")
        
        st.markdown("---")
        
        st.header("🎯 Confusion Matrix")
        # Ambil class names dari model
        class_names = list(st.session_state.classifier.model.classes_)

        # Hitung confusion matrix full (pastikan ukurannya selalu NxN)
        cm_full = confusion_matrix(
            results['y_test'],
            results['y_pred'],
            labels=class_names
        )

        # Plot Confusion Matrix dengan Plotly (tanpa error mismatch)
        fig = px.imshow(
            cm_full,
            x=class_names,
            y=class_names,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            text_auto=True,
            color_continuous_scale="Blues",
            title="Confusion Matrix"
        )

        fig.update_xaxes(side="bottom", tickangle=45)
        fig.update_layout(margin=dict(l=60, r=20, t=60, b=140), height=600)

        st.plotly_chart(fig, use_container_width=True)

        # Normalized CM (opsional, sangat membantu interpretasi)
        cm_norm = cm_full.astype('float') / (cm_full.sum(axis=1)[:, np.newaxis] + 1e-9)

        fig2 = px.imshow(
            cm_norm,
            x=class_names,
            y=class_names,
            labels=dict(x="Predicted", y="Actual", color="Proportion"),
            text_auto='.2f',
            color_continuous_scale="Blues",
            title="Normalized Confusion Matrix"
        )

        fig2.update_xaxes(side="bottom", tickangle=45)
        fig2.update_layout(margin=dict(l=60, r=20, t=60, b=140), height=600)

        st.plotly_chart(fig2, use_container_width=True)

        
        
        st.header("📊 Interpretasi Hasil")
        st.write(f"""
        - **Accuracy ({results['accuracy']:.2%})**: Proporsi prediksi yang benar dari total prediksi
        - **Precision ({results['precision']:.2%})**: Proporsi prediksi positif yang benar
        - **Recall ({results['recall']:.2%})**: Proporsi kasus positif yang terdeteksi
        - **F1-Score ({results['f1_score']:.2%})**: Harmonic mean dari Precision dan Recall
        """)