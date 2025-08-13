import os
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.tflite")
LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.txt")

print(f"[INFO] Loading model from: {MODEL_PATH}")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

# === Load Labels ===
if os.path.exists(LABELS_PATH):
    with open(LABELS_PATH, "r") as f:
        labels = [line.strip() for line in f.readlines()]
else:
    print("[WARN] labels.txt not found — using placeholder labels.")
    labels = [f"Class {i}" for i in range(interpreter.get_output_details()[0]['shape'][-1])]

# === Mediapipe Hands ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    # Prepare input array for BOTH hands (2 × 21 × 3 = 126 values, zero-padded to 276 total)
    landmarks_all = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for lm in hand_landmarks.landmark:
                landmarks_all.extend([lm.x, lm.y, lm.z])

    # Pad with zeros if less than needed
    while len(landmarks_all) < 276:
        landmarks_all.append(0.0)

    # Truncate in case of overflow
    landmarks_all = landmarks_all[:276]

    # === Run model prediction ===
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_data = np.array([landmarks_all], dtype=np.float32)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]

    pred_class = int(np.argmax(output_data))
    conf = np.max(output_data)

    # === SAFE label indexing ===
    if 0 <= pred_class < len(labels):
        text = f"{labels[pred_class]} ({conf:.2f})"
    else:
        text = f"Class {pred_class} ({conf:.2f})"

    cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Sign Language Translation", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
