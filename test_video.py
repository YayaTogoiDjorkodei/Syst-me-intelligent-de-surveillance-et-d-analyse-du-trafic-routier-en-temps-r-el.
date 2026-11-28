
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

video_path =r"C:\Users\HP\Downloads\surveillance_trafic_python\.mp4"

results = model.predict(
    source=video_path,
    conf=0.25,
    save=True,
    stream=True #retourne un générateur qui fournit les résultats progressivement, au fur et à mesure du traitement.
)

# Parcourir les résultats
for result in results:
    print("Une image a été analysée.")

print("Analyse de la vidéo terminée !")
print("Résultats enregistrés dans :", results[0].save_dir)