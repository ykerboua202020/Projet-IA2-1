# processor.py
import cv2
import pandas as pd
from ultralytics import YOLO
from database import get_session, Video, Run, DetectionEvent, CountSummary
from datetime import datetime
import os

# Mapping des classes COCO pour YOLO
# 0: person, 1: bicycle, 2: car, 7: truck
TARGET_CLASSES = [0, 1, 2, 7]
CLASS_NAMES = {0: 'personne', 1: 'bicycle', 2: 'car', 7: 'truck'}

def process_video(source_path, output_path, conf_threshold=0.3):
    # 1. Initialisation DB et Modèle
    session = get_session()
    model = YOLO('yolov8n.pt')  # Télécharge automatiquement le modèle nano

    # Créer entrées DB (Simplifié pour l'exemple)
    cap = cv2.VideoCapture(source_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Enregistrement info vidéo en DB
    db_video = Video(titre=os.path.basename(source_path), chemin=source_path, fps=fps)
    session.add(db_video)
    session.commit()
    
    db_run = Run(video_id=db_video.id, modele_yolo='yolov8n', conf_seuil=conf_threshold)
    session.add(db_run)
    session.commit()

    # Configuration écriture vidéo
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Ligne de comptage (Horizontale au milieu)
    line_y = int(height // 2)
    
    # Dictionnaire pour suivre les objets déjà comptés {track_id: bool}
    counted_ids = set()
    class_counts = {name: 0 for name in CLASS_NAMES.values()}
    
    # Historique des positions pour déterminer la direction {track_id: [y_prev, y_curr]}
    track_history = {}

    frame_idx = 0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        frame_idx += 1
        
        # 2. Détection et Suivi (Tracking)
        # persist=True est crucial pour garder les IDs entre les frames
        results = model.track(frame, persist=True, conf=conf_threshold, classes=TARGET_CLASSES, verbose=False)
        
        # Dessiner la ligne de comptage
        cv2.line(frame, (0, line_y), (width, line_y), (0, 255, 0), 2)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            cls = results[0].boxes.cls.int().cpu().tolist()

            for box, track_id, class_id in zip(boxes, track_ids, cls):
                x1, y1, x2, y2 = box
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                obj_name = CLASS_NAMES[class_id]

                # Gestion de l'historique pour le comptage
                if track_id not in track_history:
                    track_history[track_id] = []
                track_history[track_id].append(cy)
                if len(track_history[track_id]) > 2:
                    track_history[track_id].pop(0)

                # Logique de comptage (Traversée de ligne)
                if len(track_history[track_id]) == 2:
                    prev_y, curr_y = track_history[track_id]
                    # Si traverse de haut en bas ou bas en haut
                    if (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y):
                        if track_id not in counted_ids:
                            class_counts[obj_name] += 1
                            counted_ids.add(track_id)
                            
                            # Enregistrer détection spécifique en DB (échantillonnage pour ne pas saturer)
                            evt = DetectionEvent(
                                run_id=db_run.id, 
                                frame=frame_idx, 
                                objet_classe=obj_name, 
                                track_id=track_id, 
                                box_coords=str(box.numpy())
                            )
                            session.add(evt)

                # Dessin sur la vidéo (Bounding Box + Label)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
                cv2.putText(frame, f"ID:{track_id} {obj_name}", (int(x1), int(y1)-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # Affichage Overlay des compteurs
        y_offset = 30
        for name, count in class_counts.items():
            cv2.putText(frame, f"{name}: {count}", (20, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            y_offset += 30

        out.write(frame)

    # 3. Sauvegarde des stats finales en DB
    for cls_name, total in class_counts.items():
        summary = CountSummary(run_id=db_run.id, classe=cls_name, direction="total", total=total)
        session.add(summary)
    
    session.commit()
    cap.release()
    out.release()
    session.close()
    
    return class_counts