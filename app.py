import streamlit as st
import tensorflow as tf
import numpy as np

# Configuration de la page
st.set_page_config(page_title="Détecteur Respiratoire COVID-19", layout="centered")

st.title("🏥 Assistant de Diagnostic Respiratoire")
st.write("Saisissez les paramètres cliniques du patient pour obtenir une prédiction.")

# 1. Chargement du modèle sauvegardé
@st.cache_resource
def load_my_model():
    # Assurez-vous que le nom du fichier est EXACTEMENT le même que celui enregistré dans Jupyter
    return tf.keras.models.load_model('modele_respiratoire.h5')

model = load_my_model()

# 2. Interface de saisie
st.sidebar.header("Paramètres du Patient")

age = st.sidebar.number_input("Âge", min_value=0, max_value=120, value=30)
sexe = st.sidebar.selectbox("Sexe", options=[0, 1], format_func=lambda x: "Homme" if x == 1 else "Femme")
spo2 = st.sidebar.slider("Saturation en Oxygène (SpO2 %)", 70, 100, 95)
fievre = st.sidebar.radio("Fièvre ?", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non")
toux = st.sidebar.radio("Toux ?", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non")
fatigue = st.sidebar.radio("Fatigue ?", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non")

# 3. Prédiction
if st.button("Lancer l'Analyse"):
    # Organisation des données (6 caractéristiques)
    input_data = np.array([[age, sexe, spo2, fievre, toux, fatigue]])
    
    # Prédiction avec le modèle
    prediction = model.predict(input_data)
    
    # On récupère l'indice et la confiance APRÈS la prédiction
    classe_predite = np.argmax(prediction)
    confiance = np.max(prediction) * 100

    # 4. Affichage du résultat
    st.subheader("Résultat de l'Analyse")
    if classe_predite == 0: 
        st.error(f"⚠️ Probabilité de Maladie Respiratoire détectée : {confiance:.2f}%")
    else:
        st.success(f"✅ Résultat Normal (Confiance : {confiance:.2f}%)")
    
    st.info("Note : Ce système est un outil d'aide et ne remplace pas un avis médical.")