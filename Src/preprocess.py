import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

EMOTION_EMOJI = {
    "angry":    "😠",
    "disgust":  "🤢",
    "fear":     "😨",
    "happy":    "😊",
    "neutral":  "😐",
    "sad":      "😢",
    "surprise": "😲"
}

HISTORY_SIZE = 10
THRESHOLD = 0.6
emotion_history = []
raw_emotion = "neutral"  # ✅ global so label shows even on non-predict frames

def draw_emoji_text(frame, emoji, position):
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/seguiemj.ttf", 36)
    except:
        font = ImageFont.load_default()
    draw.text(position, emoji, font=font, embedded_color=True)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def stabilize_emotion(history):
    if not history:
        return "neutral"
    non_neutral = [e for e in history if e != "neutral"]
    for emotion in set(non_neutral):
        if non_neutral.count(emotion) / len(history) >= THRESHOLD:
            return emotion
    return "neutral"

def main():
    global raw_emotion

    model = tf.keras.models.load_model("models/emotion_model.h5")
    emotion_labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cap = cv2.VideoCapture(0)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (480, 360))
        frame_count += 1

        if frame_count % 2 != 0:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
        )

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.reshape(face, (1, 48, 48, 1))

            if frame_count % 5 == 0:
                prediction = model.predict(face, verbose=0)
                raw_emotion = emotion_labels[np.argmax(prediction)]
                emotion_history.append(raw_emotion)
                if len(emotion_history) > HISTORY_SIZE:
                    emotion_history.pop(0)

            # ✅ Emoji — stabilized by 6/10 ratio
            display_emotion = stabilize_emotion(emotion_history)
            emoji = EMOTION_EMOJI[display_emotion]

            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # ✅ Emoji above — ratio based
            frame = draw_emoji_text(frame, emoji, (x, y - 75))

            # ✅ Label below — raw live prediction
            cv2.putText(frame, raw_emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            cv2.imshow("Cropped Face", cv2.resize(face.reshape(48, 48), (200, 200)))

        cv2.imshow("Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()