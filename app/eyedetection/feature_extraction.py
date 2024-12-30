

































import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from math import hypot

# cap = cv2.VideoCapture(0)

# detector = dlib.get_frontal_face_detector()
# predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# def midpoint(p1, p2):
#     return int((p1.x + p2.x)/2), int((p1.y + p2.y)/2)

# font = cv2.FONT_HERSHEY_PLAIN
# while True:
#     _, frame = cap.read()
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


#     faces = detector(gray)
#     for face in faces:
#         # x, y = face.left(), face.top()
#         # x1, y1 = face.right(), face.bottom()

#         # cv2.rectangle(frame, (x,y), (x1,y1), (0,255,0),2)

#         landmarks = predictor(gray,face)
#         left_point = (landmarks.part(36).x, landmarks.part(36).y)
#         right_point = (landmarks.part(39).x, landmarks.part(39).y)
#         center_top = midpoint(landmarks.part(37), landmarks.part(38))
#         center_bottom = midpoint(landmarks.part(41), landmarks.part(40))
#         hor_line = cv2.line(frame, left_point, right_point, (0,255,0),2)
#         ver_line = cv2.line(frame, center_top, center_bottom, (0,255,0), 2)

#         hor_line_length = hypot((left_point[0]-right_point[0]), (left_point[1]- right_point[1]))
#         ver_line_length = hypot((center_top[0] - center_bottom[0]), (center_top[1] - center_bottom[1]))

#         ratio = hor_line_length / ver_line_length
        
#         if ratio>5.7:
#             cv2.putText(frame,"BLINKING", (50, 150), font, 3, (255,0,0))
    
#     cv2.imshow("Frame", frame)

#     key = cv2.waitKey(1)
#     if key == 27:
#         break
# cap.release()
# cv2.destroyAllWindows()

# Calculate eye aspect ratio (EAR) for blink detection
def calculate_ear(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Initialize Dlib's face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Define indexes for left and right eyes from facial landmarks
LEFT_EYE = slice(36, 42)
RIGHT_EYE = slice(42, 48)

# Blink threshold and consecutive frames for a blink
EAR_THRESHOLD = 0.2
CONSECUTIVE_FRAMES = 1
blink_count = 0
blink_frames = 0

# Start video capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)
        landmarks = np.array([(p.x, p.y) for p in landmarks.parts()])

        # Extract left and right eyes
        left_eye = landmarks[LEFT_EYE]
        right_eye = landmarks[RIGHT_EYE]

        # Calculate EAR for both eyes
        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        # Check if EAR is below the blink threshold
        if avg_ear < EAR_THRESHOLD:
            blink_frames += 1
        else:
            if blink_frames >= CONSECUTIVE_FRAMES:
                blink_count += 1
            blink_frames = 0

        # Draw eyes and EAR info
        for eye in [left_eye, right_eye]:
            cv2.polylines(frame, [eye], True, (0, 255, 0), 2)
        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Blinks: {blink_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Lie Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
