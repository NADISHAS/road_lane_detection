import cv2  # type: ignore
import numpy as np  # type: ignore
import matplotlib.pyplot as plt  # type: ignore

img = cv2.imread("./Data/pexels-photo-2054144.jpeg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
gray_img = cv2.dilate(gray_img, kernel=np.ones((5, 5), np.uint8))
canny = cv2.Canny(gray_img, 100, 200)
roi_vertices = [(270, 670), (600, 400), (1127, 712)]
def roi(image, vertices):
    mask = np.zeros_like(image)
    mask_color = 255
    cv2.fillPoly(mask, vertices, mask_color)
    masked_img = cv2.bitwise_and(image, mask)
    return masked_img
roi_image = roi(canny, np.array([roi_vertices], np.int32))
lines = cv2.HoughLinesP(roi_image, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
def draw_lines(image, hough_lines):
    if hough_lines is None:
        print("⚠️ No lines were detected.")
        return image
    for line in hough_lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return image
final_img = draw_lines(img.copy(), lines)
plt.imshow(final_img)
plt.xticks([])
plt.yticks([])
plt.title("Lane Detection Output")
plt.show()
