import cv2
import numpy as np


def make_coordinates(image, line_parameters):
    """Calculates the coordinates for a line based on its slope and intercept."""
    try:
        slope, intercept = line_parameters
    except TypeError:
        # Failsafe if line_parameters is None
        return None

    y1 = image.shape[0]
    # Draw lines from the bottom to roughly 60% up the image
    y2 = int(y1 * 0.6)

    # Avoid division by zero for perfectly vertical lines
    if slope == 0:
        slope = 0.0001

    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)

    return np.array([x1, y1, x2, y2])


def average_slope_intercept(image, lines):
    """Averages multiple detected line segments into a single left and right lane line."""
    left_fit = []
    right_fit = []

    if lines is None:
        return None

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        # Avoid perfectly vertical lines throwing a math error
        if x1 == x2:
            continue

        parameters = np.polyfit((x1, x2), (y1, y2), 1)
        slope = parameters[0]
        intercept = parameters[1]

        # Left lane lines have a negative slope, right lane lines have a positive slope
        if slope < -0.3:  # Filter out horizontal lines
            left_fit.append((slope, intercept))
        elif slope > 0.3:
            right_fit.append((slope, intercept))

    lines_to_return = []

    # Average the lines and calculate coordinates
    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        left_line = make_coordinates(image, left_fit_average)
        if left_line is not None: lines_to_return.append(left_line)

    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        right_line = make_coordinates(image, right_fit_average)
        if right_line is not None: lines_to_return.append(right_line)

    return np.array(lines_to_return)


def canny(image):
    """Applies grayscale, Gaussian blur, and Canny edge detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Thresholds might need minor tweaking depending on your specific video lighting
    canny_edges = cv2.Canny(blur, 50, 150)
    return canny_edges


def region_of_interest(image):
    """Masks out everything outside of a defined polygon (the road area)."""
    height = image.shape[0]
    width = image.shape[1]

    # Define a trapezoid that covers the lane area
    # You may need to adjust these coordinates based on the camera angle in your video
    polygons = np.array([
        [(int(width * 0.1), height),
         (int(width * 0.9), height),
         (int(width * 0.55), int(height * 0.6)),
         (int(width * 0.45), int(height * 0.6))]
    ])

    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image


def display_lines(image, lines):
    """Draws the final lines onto a blank image mask."""
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            if len(line) == 4:
                x1, y1, x2, y2 = line
                # Draw a green line with thickness 10
                cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 10)
    return line_image


def detect_lanes(frame):
    """Main pipeline function to process a frame and overlay lane detection."""
    # Work on a copy so we don't destructively modify the original frame
    lane_image = np.copy(frame)

    canny_image = canny(lane_image)
    cropped_image = region_of_interest(canny_image)

    # Hough Transform parameters: adjust minLineLength and maxLineGap if lanes drop out
    lines = cv2.HoughLinesP(cropped_image, 2, np.pi / 180, 100,
                            np.array([]), minLineLength=40, maxLineGap=15)

    averaged_lines = average_slope_intercept(lane_image, lines)
    line_image = display_lines(lane_image, averaged_lines)

    # Blend the original frame with the drawn lines
    combo_image = cv2.addWeighted(lane_image, 0.8, line_image, 1, 1)

    return combo_image