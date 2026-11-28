
from ultralytics import YOLO #ultralytics libreri de detction des objet ,YOLO la classe qui contioen le model de detction

model = YOLO("yolov8n.pt")

image_path = r"C:\Users\HP\Downloads\surveillance_trafic_python\.png"

# Effectuer la détection
results = model.predict( #prediction l'objet present ds l'image
    source=image_path,
    conf=0.25,
    save=True #enregister l'image
)

print("Détection terminée !")
print("Résultats enregistrés dans :", results[0].save_dir)