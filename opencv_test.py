import cv2
import numpy as np
import os

os.makedirs("results", exist_ok=True)

img = np.zeros((300, 300, 3), dtype=np.uint8)
cv2.circle(img, (150, 150), 60, (255, 255, 255), -1)

cv2.imwrite("results/test_circle.png", img)
print("이미지 저장 완료")
