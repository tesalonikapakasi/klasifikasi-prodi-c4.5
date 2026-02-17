import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn import tree
import matplotlib.pyplot as plt
import seaborn as sns

class ProdiClassifier:
    """
    Sistem Klasifikasi Rekomendasi Program Studi
    Menggunakan Decision Tree C4.5
    UNIKA De La Salle Manado
    """
    
    def __init__(self):
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.class_names = None
        
    def load_data(self, filepath):
        """
        Load data dari file CSV
        
        Parameters:
        filepath (str): Path ke file CSV dataset
        
        Returns:
        pd.DataFrame: Dataset yang sudah dimuat
        """
        try:
            df = pd.read_csv(filepath)
            print(f"✓ Dataset berhasil dimuat: {len(df)} records")
            print(f"✓ Jumlah kolom: {len(df.columns)}")
            return df
        except Exception as e:
            print(f"✗ Error loading data: {e}")
            return None
    
    def preprocess_data(self, df, target_column='Program_Studi'):
        """
        Preprocessing data:
        - Handle missing values
        - Remove duplicates
        - Split features dan target
        
        Parameters:
        df (pd.DataFrame): Dataset
        target_column (str): Nama kolom target/label
        
        Returns:
        tuple: (X, y) features dan target
        """
        print("\n" + "="*50)
        print("PREPROCESSING DATA")
        print("="*50)
        
        # Handle missing values
        print(f"Missing values sebelum: {df.isnull().sum().sum()}")
        df = df.dropna()
        print(f"Missing values setelah: {df.isnull().sum().sum()}")
        
        # Remove duplicates
        before = len(df)
        df = df.drop_duplicates()
        print(f"Duplikat dihapus: {before - len(df)} records")
        
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Store feature and class names
        self.feature_names = X.columns.tolist()
        self.class_names = sorted(y.unique().tolist())
        
        print(f"\n✓ Features: {len(self.feature_names)} atribut")
        print(f"✓ Classes: {len(self.class_names)} program studi")
        print(f"✓ Total samples: {len(X)}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data menjadi training dan testing set
        
        Parameters:
        X: Features
        y: Target
        test_size (float): Proporsi data testing (default 0.2 = 20%)
        random_state (int): Random seed untuk reproducibility
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n✓ Data Training: {len(self.X_train)} samples ({(1-test_size)*100:.0f}%)")
        print(f"✓ Data Testing: {len(self.X_test)} samples ({test_size*100:.0f}%)")
        
    def train_decision_tree(self, criterion='entropy', max_depth=None, min_samples_split=2):
        """
        Training model Decision Tree C4.5
        
        Parameters:
        criterion (str): 'entropy' untuk C4.5 (information gain)
        max_depth (int): Kedalaman maksimal tree
        min_samples_split (int): Minimum samples untuk split
        """
        print("\n" + "="*50)
        print("TRAINING DECISION TREE C4.5")
        print("="*50)
        
        self.model = DecisionTreeClassifier(
            criterion=criterion,  # 'entropy' = Information Gain (C4.5)
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("✓ Model Decision Tree berhasil ditraining")
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"✓ Cross-validation accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
    def evaluate_model(self):
        """
        Evaluasi performa model Decision Tree C4.5
        
        Returns:
        dict: Dictionary berisi metrik evaluasi
        """
        print("\n" + "="*50)
        print("EVALUASI MODEL DECISION TREE C4.5")
        print("="*50)
        
        # Prediksi
        y_pred = self.model.predict(self.X_test)
        
        # Hitung metrik
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
        
        print(f"\nMetrik Evaluasi:")
        print(f"{'='*30}")
        print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred, labels=self.class_names)
        
        # Classification Report
        print("\n" + "="*50)
        print("CLASSIFICATION REPORT")
        print("="*50)
        print(classification_report(self.y_test, y_pred, zero_division=0))
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'predictions': y_pred
        }
        
        return results
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """
        Visualisasi Confusion Matrix
        
        Parameters:
        cm: Confusion matrix
        save_path (str): Path untuk menyimpan gambar (optional)
        """
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names, 
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix - Decision Tree C4.5', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Confusion matrix disimpan: {save_path}")
        
        plt.show()
    
    def plot_decision_tree(self, save_path=None, max_depth_display=3):
        """
        Visualisasi Decision Tree
        
        Parameters:
        save_path (str): Path untuk menyimpan gambar (optional)
        max_depth_display (int): Kedalaman maksimal yang ditampilkan
        """
        plt.figure(figsize=(20, 10))
        tree.plot_tree(self.model, 
                      feature_names=self.feature_names,
                      class_names=self.class_names,
                      filled=True,
                      rounded=True,
                      fontsize=8,
                      max_depth=max_depth_display)
        plt.title('Decision Tree C4.5 Visualization', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Decision tree disimpan: {save_path}")
        
        plt.show()
    
    def get_feature_importance(self, top_n=10):
        """
        Mendapatkan feature importance dari Decision Tree
        
        Parameters:
        top_n (int): Jumlah top features yang ditampilkan
        """
        importances = self.model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        print("\n" + "="*50)
        print(f"TOP {top_n} FEATURE IMPORTANCE")
        print("="*50)
        print(feature_importance_df.head(top_n).to_string(index=False))
        
        # Visualisasi
        plt.figure(figsize=(10, 6))
        top_features = feature_importance_df.head(top_n)
        plt.barh(range(len(top_features)), top_features['Importance'])
        plt.yticks(range(len(top_features)), top_features['Feature'])
        plt.xlabel('Importance Score')
        plt.title(f'Top {top_n} Most Important Features')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        return feature_importance_df
    
    def predict_single(self, input_data):
        """
        Prediksi untuk satu data baru
        
        Parameters:
        input_data (dict atau pd.DataFrame): Data input untuk prediksi
        
        Returns:
        dict: Hasil prediksi dengan top 3 rekomendasi
        """
        # Convert dict to DataFrame jika perlu
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data
        
        # Prediksi probabilitas
        proba = self.model.predict_proba(input_df)[0]
        
        # Get top 3 predictions
        top_3_idx = np.argsort(proba)[-3:][::-1]
        
        recommendations = []
        for i, idx in enumerate(top_3_idx, 1):
            recommendations.append({
                'rank': i,
                'prodi': self.class_names[idx],
                'confidence': f"{proba[idx]*100:.2f}%",
                'probability': proba[idx]
            })
        
        return recommendations
    
    def save_model(self, filepath='model_decision_tree_c45.pkl'):
        """
        Menyimpan model yang sudah ditraining
        
        Parameters:
        filepath (str): Path untuk menyimpan model
        """
        import joblib
        
        joblib.dump(self.model, filepath)
        print(f"\n✓ Model Decision Tree C4.5 disimpan: {filepath}")
    
    def load_model(self, filepath='model_decision_tree_c45.pkl'):
        """
        Load model yang sudah disimpan
        
        Parameters:
        filepath (str): Path ke file model
        """
        import joblib
        
        self.model = joblib.load(filepath)
        print(f"✓ Model Decision Tree C4.5 berhasil dimuat dari: {filepath}")


# ============================================================
# CONTOH PENGGUNAAN
# ============================================================

if __name__ == "__main__":
    print("="*60)
    print("SISTEM KLASIFIKASI REKOMENDASI PROGRAM STUDI")
    print("UNIKA DE LA SALLE MANADO")
    print("Menggunakan Algoritma Decision Tree C4.5")
    print("="*60)
    
    # Inisialisasi classifier
    classifier = ProdiClassifier()
    
    # CONTOH 1: Jika Anda sudah punya dataset CSV
    # -----------------------------------------------
    # Uncomment baris berikut jika Anda punya file CSV:
    # df = classifier.load_data('dataset_mahasiswa.csv')
    
    # CONTOH 2: Buat sample dataset untuk testing
    # -----------------------------------------------
    print("\nMembuat sample dataset untuk demonstrasi...")
    
    # Sample data (ganti dengan data real Anda)
    np.random.seed(42)
    n_samples = 200
    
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
    print(f"✓ Sample dataset dibuat: {len(df)} records")
    
    # Preprocessing
    X, y = classifier.preprocess_data(df, target_column='Program_Studi')
    
    # Split data 80:20
    classifier.split_data(X, y, test_size=0.2)
    
    # Training Decision Tree C4.5
    classifier.train_decision_tree(criterion='entropy', max_depth=5)
    
    # Evaluasi model
    results = classifier.evaluate_model()
    
    # Feature Importance
    print("\n")
    feature_importance = classifier.get_feature_importance(top_n=10)
    
    # Visualisasi Confusion Matrix
    print("\n" + "="*50)
    print("MEMBUAT VISUALISASI")
    print("="*50)
    classifier.plot_confusion_matrix(results['confusion_matrix'], 
                                    save_path="confusion_matrix_c45.png")
    
    # Visualisasi Decision Tree (hanya 3 level untuk readability)
    classifier.plot_decision_tree(save_path="decision_tree_visualization.png", 
                                 max_depth_display=3)
    
    # Save model
    classifier.save_model()
    
    # CONTOH PREDIKSI UNTUK DATA BARU
    print("\n" + "="*50)
    print("CONTOH PREDIKSI DATA BARU")
    print("="*50)
    
    new_student = {
        'Nilai_Rata_Rata': 3,
        'Minat_Teknologi': 5,
        'Minat_Logika': 4,
        'Minat_Industri': 2,
        'Minat_Kelistrikan': 3,
        'Minat_Sipil': 2,
        'Minat_Bisnis': 2,
        'Minat_Akuntansi': 1,
        'Minat_Hukum': 1,
        'Minat_Kesehatan': 2,
        'Minat_Keperawatan': 2,
        'Minat_Pendidikan': 2,
        'Minat_Pariwisata': 2,
        'Minat_Agribisnis': 1,
        'Skill_Logika': 4,
        'Skill_Komputer': 5,
        'Skill_Numerik': 4,
        'Skill_Komunikasi': 3,
        'Skill_Teamwork': 3,
        'Skill_Pelayanan': 3,
        'Pengalaman_Organisasi': 1,
        'Pengalaman_Lomba': 1,
        'Pengalaman_Sosial': 0,
        'Kesesuaian_Prodi': 4,
        'Keyakinan_Berprestasi': 4,
        'Kenyamanan_Lingkungan': 4
    }
    
    print("\nData Mahasiswa:")
    print("-" * 50)
    print(f"Minat Teknologi: {new_student['Minat_Teknologi']}/5")
    print(f"Minat Logika: {new_student['Minat_Logika']}/5")
    print(f"Skill Komputer: {new_student['Skill_Komputer']}/5")
    print(f"Skill Logika: {new_student['Skill_Logika']}/5")
    
    recommendations = classifier.predict_single(new_student)
    
    print("\n" + "="*50)
    print("HASIL REKOMENDASI PROGRAM STUDI")
    print("="*50)
    for rec in recommendations:
        print(f"\n{rec['rank']}. {rec['prodi']}")
        print(f"   Confidence: {rec['confidence']}")
        print(f"   Probabilitas: {rec['probability']:.4f}")
    
    print("\n" + "="*60)
    print("PROSES SELESAI")
    print("="*60)
    print("\nFile yang dihasilkan:")
    print("1. confusion_matrix_c45.png - Visualisasi Confusion Matrix")
    print("2. decision_tree_visualization.png - Visualisasi Pohon Keputusan")
    print("3. model_decision_tree_c45.pkl - Model tersimpan")
    print("\nModel siap digunakan untuk prediksi data baru!")
    print("="*60)