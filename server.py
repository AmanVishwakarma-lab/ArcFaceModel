import os
import cv2
import numpy as np
import pickle
from flask import Flask, request, jsonify
from sklearn.metrics.pairwise import cosine_similarity

from utils.face_utils import detect_faces, get_embedding

# ---------------- CONFIG ---------------- #

EMBEDDINGS_PATH = "encodings/face_embeddings.pkl"
THRESHOLD = 0.45   # ArcFace cosine similarity threshold

# ---------------------------------------- #

app = Flask(__name__)

# -------- LOAD EMBEDDINGS AT START ------- #

if not os.path.exists(EMBEDDINGS_PATH):
    raise FileNotFoundError("❌ face_embeddings.pkl not found. Run embedding_generator.py first.")

with open(EMBEDDINGS_PATH, "rb") as f:
    known_embeddings = pickle.load(f)

print(f"✅ Loaded {len(known_embeddings)} known faces")

# ---------------------------------------- #

@app.route("/recognize", methods=["POST"])
def recognize():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Invalid image"}), 400

    faces = detect_faces(img)

    if len(faces) == 0:
        return jsonify({"recognized_faces": []})

    recognized = []

    for face in faces:
        x1, y1, x2, y2 = face
        face_img = img[y1:y2, x1:x2]

        if face_img.size == 0:
            recognized.append("unknown")
            continue

        emb = get_embedding(face_img)

        if emb is None:
            recognized.append("unknown")
            continue

        emb = np.array(emb).reshape(1, -1)

        best_match = "unknown"
        best_score = 0.0

        for name, known_emb in known_embeddings.items():
            known_emb = np.array(known_emb).reshape(1, -1)

            score = cosine_similarity(emb, known_emb)[0][0]

            if score > best_score and score > THRESHOLD:
                best_score = score
                best_match = name

        recognized.append(best_match)

    return jsonify({"recognized_faces": recognized})


# ---------------- RUN SERVER ---------------- #

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
