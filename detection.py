import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

#print("lulu")
def compute_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(cos))
    return angle

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)
    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )
        h, w, _ = frame.shape
        lm = hand.landmark

        # Thumb
        thumb_cmc = (lm[1].x * w, lm[1].y * h)
        thumb_mcp = (lm[2].x * w, lm[2].y * h)
        thumb_tip = (lm[4].x * w, lm[4].y * h)
        thumb_angle = compute_angle(thumb_cmc, thumb_mcp, thumb_tip)

        # Index
        index_mcp = (lm[5].x * w, lm[5].y * h)
        index_pip = (lm[6].x * w, lm[6].y * h)
        index_tip = (lm[8].x * w, lm[8].y * h)
        index_angle = compute_angle(index_mcp, index_pip, index_tip)

        # Middle
        middle_mcp = (lm[9].x * w, lm[9].y * h)
        middle_pip = (lm[10].x * w, lm[10].y * h)
        middle_tip = (lm[12].x * w, lm[12].y * h)
        middle_angle = compute_angle(middle_mcp, middle_pip, middle_tip)

        # Ring
        ring_mcp = (lm[13].x * w, lm[13].y * h)
        ring_pip = (lm[14].x * w, lm[14].y * h)
        ring_tip = (lm[16].x * w, lm[16].y * h)
        ring_angle = compute_angle(ring_mcp, ring_pip, ring_tip)

        # Pinky
        pinky_mcp = (lm[17].x * w, lm[17].y * h)
        pinky_pip = (lm[18].x * w, lm[18].y * h)
        pinky_tip = (lm[20].x * w, lm[20].y * h)
        pinky_angle = compute_angle(pinky_mcp, pinky_pip, pinky_tip)

        angles = [
            int(thumb_angle),
            int(index_angle),
            int(middle_angle),
            int(ring_angle),
            int(pinky_angle)
        ]

        cv2.putText(frame, f"Angles: {angles}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Hand Tracking", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
cap.release()
cv2.destroyAllWindows()