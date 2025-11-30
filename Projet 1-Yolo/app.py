# app.py
import streamlit as st
import os
import pandas as pd
from database import init_db, get_session, CountSummary, Run
from processor import process_video

# Initialiser la DB au démarrage
init_db()

st.title("Projet 1 : Détection & Comptage YOLOv8")
st.markdown("**Cours:** IA2 - Vision artificielle | **Étudiant:** Yani Kerboua\n\nhttps://github.com/ykerboua202020/Projet-IA2-1/")

# Sidebar pour configuration
st.sidebar.header("Configuration")
conf_seuil = st.sidebar.slider("Seuil de confiance (Confidence)", 0.1, 1.0, 0.3)
st.sidebar.info("Modèle : YOLOv8n")
model_select = "yolov8n"

# Section Upload
st.header("1. Charger une vidéo")
uploaded_file = st.file_uploader("Choisir un fichier vidéo (mp4, avi)", type=['mp4', 'avi'])

if uploaded_file is not None:
    # Sauvegarder temporairement
    os.makedirs("videos", exist_ok=True)
    input_path = os.path.join("videos", "input_video.mp4")
    output_path = os.path.join("videos", "output_annotated.mp4")
    
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.video(input_path)
    
    if st.button("Lancer l'analyse"):
        with st.spinner('Analyse en cours avec YOLOv8... Cela peut prendre du temps.'):
            # Lancer le processing
            try:
                final_counts = process_video(input_path, output_path, conf_threshold=conf_seuil)
                st.success("Analyse terminée !")
                
                # Affichage des résultats
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Résultats Vidéo")
                    # Note: Streamlit peut avoir besoin de re-encoder pour afficher, 
                    # mais le fichier est dispo
                    st.video("videos\output_annotated.mp4")
                
                with col2:
                    st.subheader("Statistiques")
                    df_res = pd.DataFrame(list(final_counts.items()), columns=['Classe', 'Total'])
                    st.table(df_res)
                    
                    # Graphique simple
                    st.bar_chart(df_res.set_index('Classe'))
                
                # Option de téléchargement CSV
                csv = df_res.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Télécharger rapport CSV",
                    csv,
                    "resultats.csv",
                    "text/csv"
                )
                
            except Exception as e:
                st.error(f"Une erreur est survenue : {e}")

# Section Historique (Lecture DB)
st.header("2. Historique des Analyses")
if st.checkbox("Afficher les données de la base"):
    session = get_session()
    runs = session.query(Run).all()
    data = []
    for r in runs:
        # Récupérer les totaux pour ce run
        sums = session.query(CountSummary).filter_by(run_id=r.id).all()
        txt_sums = ", ".join([f"{s.classe}: {s.total}" for s in sums])
        data.append({
            "ID Run": r.id, 
            "Date": r.date_lancement, 
            "Modèle": r.modele_yolo,
            "Résultats": txt_sums
        })
    
    if data:
        st.dataframe(pd.DataFrame(data))
    else:
        st.info("Aucune donnée en base pour le moment.")
    session.close()