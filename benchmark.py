
import cv2
import time
from ultralytics import YOLO

# Charger le modèle
model = YOLO("yolov8n.pt")

# Chemin de la vidéo
video_path =r"C:\Users\HP\Downloads\surveillance_trafic_python\.mp4"

# Ouvrir la vidéo
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la vidéo.")
    exit()

# Informations sur la vidéo
video_fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("FPS de la vidéo :", video_fps)
print("Nombre total d'images :", total_frames)

# Initialiser les compteurs
frames_processed = 0
inference_time = 0

# Échauffement du modèle
success, frame = cap.read()

if success:
    model.predict(frame, verbose=False)

# Revenir au début de la vidéo
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# Début du chronométrage
start_time = time.perf_counter()

while True:
    success, frame = cap.read()

    if not success:
        break

    # Mesurer le temps de détection
    t1 = time.perf_counter()

    model.predict(frame, verbose=False)

    t2 = time.perf_counter()

    inference_time += t2 - t1
    frames_processed += 1

# Fin du chronométrage
end_time = time.perf_counter()

cap.release()

# Calcul des performances
total_time = end_time - start_time

fps_global = frames_processed / total_time
fps_inference = frames_processed / inference_time

print("\n===== RESULTATS DU TEST =====")
print("Images traitées :", frames_processed)
print("Temps total :", round(total_time, 2), "secondes")
print("Temps de détection :", round(inference_time, 2), "secondes")
print("FPS global :", round(fps_global, 2))
print("FPS détection :", round(fps_inference, 2))
