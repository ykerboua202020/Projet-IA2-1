# Projet 1 : Application de Détection et Comptage d'Objets avec YOLOv8

## Description du Projet

Ce projet est une application web complète de vision par ordinateur développée avec **Python** et **Streamlit**. Elle utilise le modèle d'intelligence artificielle **YOLOv8** pour détecter, suivre et compter des objets en mouvement dans une vidéo.

Toutes les données d'analyse (vidéos, détections, statistiques) sont automatiquement sauvegardées dans une base de données relationnelle **SQLite**.

### Objectifs atteints
*   **Détection :** Identification en temps réel de 4 classes spécifiques (Voiture, Camion, Personne, Bicyclette).
*   **Suivi (Tracking) :** Attribution d'un ID unique à chaque objet pour le suivre à travers les frames.
*   **Comptage :** Implémentation d'une **ligne de comptage virtuelle**. Le compteur s'incrémente uniquement lorsqu'un objet traverse la ligne.
*   **Base de données :** Stockage structuré des utilisateurs, vidéos et résultats d'analyse.
*   **Export :** Génération d'une vidéo annotée et d'un rapport CSV.

---

## Technologies Utilisées

*   **Langage :** Python 3.9+
*   **Interface Web :** Streamlit
*   **Vision par Ordinateur :** Ultralytics YOLOv8, OpenCV
*   **Base de Données :** SQLite, SQLAlchemy
*   **Manipulation de données :** Pandas, NumPy

---

## Installation et Configuration

Suivez ces étapes pour lancer le projet localement.

### 1. Cloner le dépôt
Récupérez le code source depuis GitHub ou décompressez le dossier du projet.

### 2. Installer les dépendances
Assurez-vous d'avoir Python installé. Il est recommandé d'utiliser un environnement virtuel.