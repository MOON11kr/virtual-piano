import cv2
import numpy as np
import pygame
import os

pygame.mixer.init()

SOUND_FOLDER = r"D:\Magic brush\piano-mp3-master\piano-mp3"

white_keys = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
black_keys = ['C#', 'D#', '', 'F#', 'G#', 'A#', '']

sounds = {}
for key in white_keys + [k for k in black_keys if k != '']:
    filename = f"{key}4.mp3"
    filepath = os.path.join(SOUND_FOLDER, filename)
    if os.path.exists(filepath):
        sounds[key] = pygame.mixer.Sound(filepath)
    else:
        print(f"Warning: Sound file not found: {filepath}")

white_key_width = 80
white_key_height = 250
black_key_width = 50
black_key_height = 150
keys_start_y = 250

lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

pressed_key = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    fingertip = None
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 700:
            M = cv2.moments(c)
            if M["m00"] > 0:
                fingertip = (
                    int(M["m10"] / M["m00"]),
                    int(M["m01"] / M["m00"])
                )
                cv2.circle(frame, fingertip, 10, (0, 0, 255), -1)

    for i, key in enumerate(white_keys):
        x = i * white_key_width
        y = keys_start_y
        color = (255, 255, 255)
        thickness = 2

        if fingertip and x < fingertip[0] < x + white_key_width and \
           y < fingertip[1] < y + white_key_height:
            color = (0, 255, 0)
            thickness = -1
            if pressed_key != key and key in sounds:
                sounds[key].play()
                pressed_key = key

        cv2.rectangle(
            frame, (x, y), (x + white_key_width, y + white_key_height),
            color, thickness
        )
        cv2.putText(
            frame, key + '4', (x + 20, y + 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2
        )

    black_key_positions = [
        white_key_width - black_key_width // 2,
        2 * white_key_width - black_key_width // 2,
        None,
        4 * white_key_width - black_key_width // 2,
        5 * white_key_width - black_key_width // 2,
        6 * white_key_width - black_key_width // 2,
        None
    ]

    for i, key in enumerate(black_keys):
        if key == '':
            continue
        x = black_key_positions[i]
        y = keys_start_y
        color = (0, 0, 0)
        thickness = 2

        if fingertip and x < fingertip[0] < x + black_key_width and \
           y < fingertip[1] < y + black_key_height:
            color = (0, 255, 0)
            thickness = -1
            if pressed_key != key and key in sounds:
                sounds[key].play()
                pressed_key = key

        cv2.rectangle(
            frame, (x, y), (x + black_key_width, y + black_key_height),
            color, thickness
        )
        cv2.putText(
            frame, key + '4', (x + 10, y + 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )

    if fingertip:
        on_white = any(
            x < fingertip[0] < x + white_key_width and
            keys_start_y < fingertip[1] < keys_start_y + white_key_height
            for x in [i * white_key_width for i in range(len(white_keys))]
        )
        on_black = any(
            x < fingertip[0] < x + black_key_width and
            keys_start_y < fingertip[1] < keys_start_y + black_key_height
            for x in [pos for pos in black_key_positions if pos is not None]
        )
        if not (on_white or on_black):
            pressed_key = None
    else:
        pressed_key = None

    cv2.putText(
        frame, "Virtual Piano - Use red fingertip (Press 'q' to quit)",
        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )

    cv2.imshow("Virtual Piano", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
