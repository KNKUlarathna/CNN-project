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

def draw_emoji(frame, emoji, position):
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/seguiemj.ttf", 36)
    except:
        font = ImageFont.load_default()
    draw.text(position, emoji, font=font, embedded_color=True)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def show_preprocessing_steps(original_frame, gray, face_coords):
    """Display each preprocessing step in its own window."""
    x, y, w, h = face_coords

    # ✅ Step 0: Original color frame
    cv2.imshow("Step 0 - Original", original_frame)

    # ✅ Step 1: Full grayscale frame
    cv2.imshow("Step 1 - Grayscale", gray)

    # ✅ Step 2: Cropped face (grayscale, original size)
    face_cropped = gray[y:y+h, x:x+w]
    cv2.imshow("Step 2 - Cropped Face", cv2.resize(face_cropped, (200, 200)))

    # ✅ Step 3: Resized to 48x48
    face_resized = cv2.resize(face_cropped, (48, 48))
    cv2.imshow("Step 3 - Resized 48x48", cv2.resize(face_resized, (200, 200)))

    # ✅ Step 4: Normalized (pixel values 0-1, scaled back to 0-255 for display)
    face_normalized = face_resized / 255.0
    face_display = (face_normalized * 255).astype(np.uint8)
    cv2.imshow("Step 4 - Normalized", cv2.resize(face_display, (200, 200)))

    # ✅ Step 5: CNN input shape — show as flat visual (1, 48, 48, 1) → (48, 48)
    face_cnn = np.reshape(face_normalized, (1, 48, 48, 1))
    cv2.imshow("Step 5 - CNN Input (48x48x1)", cv2.resize(face_cnn[0, :, :, 0], (200, 200)))

def main():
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

        frame_count += 1
        if frame_count % 2 != 0:
            continue

        # ✅ Keep original for display
        original_frame = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5
        )

        for (x, y, w, h) in faces:

            # ✅ Show all preprocessing steps for first detected face
            show_preprocessing_steps(original_frame, gray, (x, y, w, h))

            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.reshape(face, (1, 48, 48, 1))

            prediction = model.predict(face, verbose=0)
            emotion = emotion_labels[np.argmax(prediction)]

            emoji = EMOTION_EMOJI[emotion]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            frame = draw_emoji(frame, emoji, (x, y - 75))
            cv2.putText(frame, emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("real time emotion detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()