import cv2
import numpy as np
import time
import math

def read_image(path):
    image = cv2.imread(path)
    return image


def convert_to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

def darken_image(image, factor=0.6):
    darkened = cv2.convertScaleAbs(image, alpha=factor, beta=0)
    return darkened

def apply_gaussian_blur(image, kernel_size=(15, 15)):
    return cv2.GaussianBlur(image, kernel_size, 0)


def apply_canny(image, low_threshold, high_threshold):
    return cv2.Canny(image, low_threshold, high_threshold)


def region_of_interest(image):
    height = image.shape[0]
    width = image.shape[1]

    # A polygon that includes the triangle and the area below it
    polygons = np.array([[
        (0, height),        # Bottom left
        (0, 550),           # Left edge of triangle base
        (650, 65),          # Apex of triangle
        (1300, 550),        # Right edge of triangle base
        (1300, height)      # Bottom right
    ]])

    mask = np.zeros_like(image)

    cv2.fillPoly(mask, polygons, 255) # ROI White

    masked_image = cv2.bitwise_and(image, mask)

    return masked_image




def detect_lines(image):
    lines = cv2.HoughLinesP(image, 2, np.pi / 180, 100, np.array([]), minLineLength=40, maxLineGap=5)
    vertical_lines = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))

            angle = abs(angle) # Normalize angle to [0, 180)

            if (15 < angle < 75) or (105<angle<165):
                vertical_lines.append(line)

    return vertical_lines



def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            cv2.line(line_image, (x1, y1), (x2, y2), (139, 0, 0), 10)
    return line_image


def combine_images(base_image, overlay_image, alpha=0.8, beta=1, gamma=1):
    return cv2.addWeighted(base_image, alpha, overlay_image, beta, gamma)

def get_line_directions(lines):
    left_slopes = []
    right_slopes = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)
            if x2 == x1:
                continue  # avoid division by zero
            slope = (y2 - y1) / (x2 - x1)
            if slope < -0.5:  # Threshold
                left_slopes.append(slope)
            elif slope > 0.5:
                right_slopes.append(slope)

    return left_slopes, right_slopes

def decide_direction(left_slopes, right_slopes):
    if not left_slopes and not right_slopes:
        return "No Lanes Detected"

    avg_left = np.mean(left_slopes) if left_slopes else 0
    avg_right = np.mean(right_slopes) if right_slopes else 0

    if avg_left < -0.5 and avg_right > 0.5:
        return "Forward"
    elif avg_left < -1 and not right_slopes:
        return "Left"
    elif avg_right > 1 and not left_slopes:
        return "Right"
    else:
        return "Unknown"

def steering_decision(image, lines):
    if lines is None:
        return "No Lanes Detected"

    height, width, _ = image.shape
    frame_center = width / 2

    lane_x_positions = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        lane_x_positions.extend([x1, x2])

    if not lane_x_positions:
        return "No Lanes Detected"

    lane_center = np.mean(lane_x_positions)

    deviation = lane_center - frame_center

    if abs(deviation) < 70:
        return "Straight"
    elif deviation < -70:
        return "Left"
    else:
        return "Right"


def fill_lane_area(frame, lines, color=(0, 255, 255)):
    if lines is None:
        return frame

    left_points = []
    right_points = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        slope = (y2 - y1) / (x2 - x1 + 1e-6)  # small epsilon to avoid division by zero
        if slope < 0:
            left_points += [(x1, y1), (x2, y2)]
        else:
            right_points += [(x1, y1), (x2, y2)]

    if left_points and right_points:
        # Sort points: left points by y descending, right points by y ascending
        left_points = sorted(left_points, key=lambda point: point[1], reverse=True)
        right_points = sorted(right_points, key=lambda point: point[1])

        # Combine into one polygon
        polygon_points = np.array(left_points + right_points, dtype=np.int32)

        # Fill the polygon
        cv2.fillPoly(frame, [polygon_points], color)

    return frame


def objectDetection(road_area, combined_mask, combo_image,COLOUR):
    lower_colour = np.array(COLOUR)
    upper_colour = np.array(COLOUR)

    pink_mask = cv2.inRange(road_area, lower_colour, upper_colour)

    object_mask = cv2.bitwise_and(pink_mask, cv2.bitwise_not(combined_mask))
    _, binary_mask = cv2.threshold(object_mask, 254, 255, cv2.THRESH_BINARY)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    max_area = 0
    largest_label = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > max_area:
            max_area = area
            largest_label = i

    detected = False
    if max_area>700:
        largest_component_mask = np.uint8((labels == largest_label) * 255)  # Create mask of largest component
        contours, _ = cv2.findContours(largest_component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # Find contours
        cv2.drawContours(combo_image, contours, -1, (0, 0, 255), 4)  # Green line
        detected = True

    return combo_image,detected

def BGR_white_mask(image1):
    image = np.copy(image1)

    # Convert BGR to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 10, 210])  # Slightly higher saturation, higher brightness
    upper_white = np.array([180, 40, 255])  # Allow off-whites, not dull gray tones

    mask = cv2.inRange(hsv, lower_white, upper_white)

    return mask

def BGR_yellow_mask(image1):
    image = np.copy(image1)

    # Convert BGR to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_yellow = np.array([0, 35, 20])   # Light yellow
    upper_yellow = np.array([35, 255, 255]) # Deep/dark yellow

    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    return mask


def BGR_grey_mask(image1):
    image = np.copy(image1)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV) # Convert to HSV

    lower_gray = np.array([0, 0, 5])  # Very dark gray
    upper_gray = np.array([180, 40, 255])  # Bright white

    mask = cv2.inRange(hsv, lower_gray, upper_gray)

    return mask


def process_frame(frame):
    COLOUR = [0,255,0] #GREEN COLOUR FOR ROAD

    lane_image = np.copy(frame)
    yellow_mask = BGR_yellow_mask(lane_image)
    white_mask = BGR_white_mask(lane_image)
    yellow_white_mask = yellow_mask + white_mask
    blur = apply_gaussian_blur(yellow_white_mask)
    canny = apply_canny(blur, 50, 150)
    cropped_image = region_of_interest(canny)
    lines = detect_lines(cropped_image)

    line_image = display_lines(lane_image, lines)
    road_area = np.copy(lane_image)
    road_area = fill_lane_area(road_area, lines, color=tuple(COLOUR))

    final_road_image = cv2.addWeighted(road_area, 0.6, line_image, 0.3, 0)
    line_image = apply_gaussian_blur(line_image, (5, 5))

    greymask = BGR_grey_mask(lane_image)
    combined_mask = yellow_white_mask+greymask


    left_slopes, right_slopes = get_line_directions(lines)
    lane_direction = decide_direction(left_slopes, right_slopes)
    steering_direction = steering_decision(frame, lines)

    combo_image = combine_images(final_road_image, line_image)
    combo_image, objectDetected = objectDetection(road_area, combined_mask, combo_image,COLOUR)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combo_image, f'Lane: {lane_direction}', (50, 50), font, 1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(combo_image, f'Steering: {steering_direction}', (50, 100), font, 1, (255, 255, 255), 2, cv2.LINE_AA)

    if objectDetected == True:
        cv2.putText(combo_image, 'OBJECT DETECTED: YES', (50, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(combo_image, 'APPLY BRAKE', (50, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(combo_image, 'OBJECT DETECTED: NO', (50, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    return combo_image

def process_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_skip = 3  # process every 3rd frame

    while cap.isOpened():
        for _ in range(frame_skip - 1):
            cap.read()  # skip frames to downsample

        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()
        frame = cv2.resize(frame, (1300, 700))
        processed_frame = process_frame(frame)
        elapsed_time = time.time() - start_time
        print(f"Processed frame in {elapsed_time:.3f} seconds")

        cv2.imshow('Lane Detection Video', processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def process_picamera():
    # Initialize Picamera2
    picam2 = Picamera2()

    # Configure camera (adjust these settings based on your needs)
    config = picam2.create_preview_configuration(
        main={"size": (1280, 720), "format": "RGB888"},
        controls={"FrameRate": 30}  # Start with higher FPS, we'll downsample
    )
    picam2.configure(config)
    picam2.start()

    # Target processing FPS
    target_fps = 7
    frame_interval = 1.0 / target_fps
    last_time = time.time()

    try:
        while True:
            current_time = time.time()
            elapsed = current_time - last_time

            # Only process if enough time has passed for our target FPS
            if elapsed >= frame_interval:
                # Capture frame
                frame = picam2.capture_array()

                # Process frame
                processed_frame = process_frame(frame)

                # Display frame
                cv2.imshow('PiCamera Lane Detection', processed_frame)

                # Update last processing time
                last_time = current_time

                # Check for quit command
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:
        picam2.stop()
        cv2.destroyAllWindows()

def main():
    video_path = 'vid1.mp4'   # or 0 for webcam
    process_video(video_path)
    #process_picamera()

if __name__ == "__main__":
    main()









