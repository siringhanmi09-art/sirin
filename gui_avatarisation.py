import cv2
import torch
import numpy as np
from ultralytics import YOLO
from PIL import Image
from animegan2_pytorch import AnimeGAN

# === Fichiers ===
video_path = "ma_video.mp4"          # vidéo d'entrée
output_path = "ma_video_avatarisee.mp4"  # vidéo de sortie

# Charger YOLO (COCO)
yolo = YOLO("yolov8n.pt")  # déjà téléchargé

# Charger AnimeGAN
anime_model = AnimeGAN(pretrained="face_paint_512_v2")  # modèle anime Hayao

# Ouvrir la vidéo
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la vidéo")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

print("Vidéo en cours de traitement...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # === Détection des armes avec YOLO ===
    results = yolo(frame)
    mask_weapon = np.zeros((h, w), dtype=np.uint8)
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = yolo.names[cls]
            if label in ["knife", "scissors"]:  # classes à masquer
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                mask_weapon[y1:y2, x1:x2] = 255

    # === Flouter l'arrière-plan (tout sauf la personne) ===
    # Pour simplifier, on floute tout sauf le centre (personne)
    mask_person = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w//2, h//2
    radius = min(w, h)//3
    cv2.circle(mask_person, (cx, cy), radius, 255, -1)
    mask_bg = cv2.bitwise_not(mask_person)

    blurred = cv2.GaussianBlur(frame, (31,31), 0)
    frame_bg = cv2.bitwise_and(blurred, blurred, mask=mask_bg)
    frame_fg = cv2.bitwise_and(frame, frame, mask=mask_person)
    frame_combined = cv2.add(frame_fg, frame_bg)

    # === Masquer les armes ===
    frame_combined[mask_weapon==255] = 0

    # === AnimeGAN pour visage ===
    img_rgb = cv2.cvtColor(frame_combined, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    anime_img = anime_model(pil_img)
    frame_final = cv2.cvtColor(np.array(anime_img), cv2.COLOR_RGB2BGR)

    # === Afficher et sauvegarder ===
    cv2.imshow("Avatarisation Vidéo", frame_final)
    out.write(frame_final)

    if cv2.waitKey(1) & 0xFF == 27:  # Échap pour quitter
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Vidéo avatarisée enregistrée ici : {output_path}")
