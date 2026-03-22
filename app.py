import os
import time
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from mask_detector import preprocess_face


def main(model_path='mask_detector.h5'):
    # Load model
    if not os.path.exists(model_path):
        print(f"Model file '{model_path}' not found. Run train.py first to create it.")
        return

    model = load_model(model_path)

    # use Haar cascade face detector bundled with OpenCV for simplicity
    face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    detector = cv2.CascadeClassifier(face_cascade_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('Cannot open webcam')
        return

    print('Press q to quit')
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

        for (x, y, w, h) in faces:
            # Extract ROI
            face = frame[y:y+h, x:x+w]
            try:
                prob = model.predict(preprocess_face(face))
            except Exception:
                # fallback: resize and normalize
                face_resized = cv2.resize(face, (224, 224))
                face_resized = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
                face_resized = np.expand_dims(face_resized, axis=0)
                face_resized = face_resized.astype('float32') / 127.5 - 1.0
                prob = model.predict(face_resized)

            prob_mask = float(prob[0][0])
            label = 'MASK' if prob_mask > 0.5 else 'NO MASK'
            color = (0, 255, 0) if label == 'MASK' else (0, 0, 255)

            cv2.putText(frame, f"{label}: {prob_mask:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        cv2.imshow('Mask Detector', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--model', default='mask_detector.h5')
    args = p.parse_args()
    main(model_path=args.model)
