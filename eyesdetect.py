import cv2
import mediapipe as mp
import numpy as np
import serial
import time

# ---------------- SERIAL CONNECTION ----------------
arduino = serial.Serial("COM3", 9600)   # CHANGE COM PORT
time.sleep(2)

# ---------------- MEDIAPIPE SETUP ----------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

# Eye landmark points
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def eye_aspect_ratio(eye_points, landmarks, w, h):
    p1 = (int(landmarks[eye_points[0]].x * w), int(landmarks[eye_points[0]].y * h))
    p2 = (int(landmarks[eye_points[1]].x * w), int(landmarks[eye_points[1]].y * h))
    p3 = (int(landmarks[eye_points[2]].x * w), int(landmarks[eye_points[2]].y * h))
    p4 = (int(landmarks[eye_points[3]].x * w), int(landmarks[eye_points[3]].y * h))
    p5 = (int(landmarks[eye_points[4]].x * w), int(landmarks[eye_points[4]].y * h))
    p6 = (int(landmarks[eye_points[5]].x * w), int(landmarks[eye_points[5]].y * h))

    vertical1 = euclidean(p2, p6)
    vertical2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

EAR_THRESHOLD = 0.22   # adjust if needed
CLOSED_FRAMES = 5      # how many frames eye must be closed to trigger buzzer
counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    status = "NO FACE"
    color = (255, 255, 0)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            left_ear = eye_aspect_ratio(LEFT_EYE, landmarks, w, h)
            right_ear = eye_aspect_ratio(RIGHT_EYE, landmarks, w, h)

            avg_ear = (left_ear + right_ear) / 2

            if avg_ear < EAR_THRESHOLD:
                counter += 1
                status = "EYES CLOSED"
                color = (0, 0, 255)

                if counter >= CLOSED_FRAMES:
                    arduino.write(b'1')   # buzzer ON
            else:
                counter = 0
                status = "EYES OPEN"
                color = (0, 255, 0)
                arduino.write(b'0')       # buzzer OFF

            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.putText(frame, status, (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("Eye Detection + Buzzer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

arduino.write(b'0')  # buzzer OFF before exit
cap.release()
cv2.destroyAllWindows()
arduino.close()
