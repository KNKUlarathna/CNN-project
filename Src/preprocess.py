import cv2
import numpy as np
import tensorflow as tf

def main():
    # ===== Load Model =====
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


        #frame_count += 1
       # if frame_count % 2 != 0:
           # continue

        # Step 1: Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Step 2: Detect face
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:

            # Step 3: Crop face
            face = gray[y:y+h, x:x+w]

            # Step 4: Resize to 48x48
            face = cv2.resize(face, (48, 48))

            # Step 5: Normalize
            face = face / 255.0

            # Step 6: Reshape for CNN (batch, height, width, channels)
            face = np.reshape(face, (1, 48, 48, 1))

             # Predict
            prediction = model.predict(face, verbose=0)
            confidence = np.max(prediction)
            predicted_index = np.argmax(prediction)
            emotion = emotion_labels[predicted_index]

            # If neutral but low confidence, ignore it
            if emotion == "neutral" and confidence < 0.6:
                emotion = "          "

            #print the face shape for debugging
            print(face.shape)
            
            
            
            # Draw rectangle for visualization
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

             # Put label
            cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

        cv2.imshow("real time emotion detection", frame)
        cv2.imshow("Cropped Face", cv2.resize(face.reshape(48,48), (200,200)))
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()