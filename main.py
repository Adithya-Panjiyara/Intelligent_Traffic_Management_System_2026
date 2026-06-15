# Import necessary packages
import time
import os
import cv2
import csv
import numpy as np
from tracker import *
from datetime import datetime


tracker = EuclideanDistTracker()
greenack = 0
redack = 1
redack1 = 1
greenack1 = 0
dt1 = 0
dt2 = 0

# Initialize the videocapture object
video_path = 'Videos\Road_traffic.mp4'
cap = cv2.VideoCapture(video_path)
video_name = os.path.basename(video_path)
input_size = 320

# Detection confidence threshold
confThreshold = 0.4
nmsThreshold = 0.5

font_color = (52,235,198)
font_size = 0.5

speed_line_1 = 300
speed_line_2 = 500

road_center_x = 640

# Lane gate positions
left_lane_gate_y = 420
right_lane_gate_y = 300

left_lane_ids = []
right_lane_ids = []

# Store Coco Names in a list
classesFile = "YOLO Algorithm files/coco.names"
classNames = open(classesFile).read().strip().split('\n')

# class index for our required detection classes
required_class_index = [2, 3, 5, 7]

# Model Files
modelConfiguration = 'YOLO Algorithm files/yolov3-320.cfg'
modelWeigheights = 'YOLO Algorithm files/yolov3.weights'

# configure the network model
net = cv2.dnn.readNetFromDarknet(modelConfiguration, modelWeigheights)

net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

np.random.seed(42)
colors = np.random.randint(0, 255, size=(len(classNames), 3), dtype='uint8')

# Handles red signal timing
def redLight(img):
    global redack
    global redack1
    global greenack
    global greenack1
    global dt2
    global dt1

    if redack == 1:
        if redack1 == 1:
            dt2 = int(("%s" % datetime.now().second))
            redack1 = 0
        dt1 = int(("%s" % datetime.now().second))
        cc = 0
        cc2 = 0
        if dt1 > dt2:
            cc = dt1
            cc2 = dt2
        else:
            cc = dt2
            cc2 = dt1
        if cc < (cc2 + 20):
            cv2.circle(img, (530, 30), 14, (0, 0, 255), -1)
            cv2.circle(img, (430, 65), 14, (0, 255, 0), -1)
            str1 = str(dt1 - dt2)
            cv2.putText(img, str1, (550, 30), cv2.FONT_HERSHEY_SIMPLEX, font_size, font_color, 1)
            cv2.putText(img, str1, (450, 69), cv2.FONT_HERSHEY_SIMPLEX, font_size, font_color, 1)
            greenack = 0
        else:
            greenack = 1
            greenack1 = 1
            redack = 0

# Handles green signal timing
def greenLight(img, density):
    global redack
    global redack1
    global greenack
    global greenack1
    global dt2
    global dt1
    
    global green_time

    # ---------------- AI TRAFFIC DECISION ----------------

    # Combined average speed
    combined_avg_speed = (
        left_average_speed + right_average_speed
    ) / 2

    # Heavy congestion
    if density >= 15 and combined_avg_speed < 20:

        green_time = 45

    # Moderate traffic
    elif density >= 10 and combined_avg_speed < 40:

        green_time = 30

    # Smooth traffic
    else:

        green_time = 15

    # ----------------------------------------------------

    if greenack == 1:
        if greenack1 == 1:
            dt2 = int(("%s" % datetime.now().second))
            greenack1 = 0
        dt1 = int(("%s" % datetime.now().second))
        cc = 0
        cc2 = 0
        if dt1 > dt2:
            cc = dt1
            cc2 = dt2
        else:
            cc = dt2
            cc2 = dt1
        if cc < cc2 + green_time:
            cv2.circle(img, (530, 65), 14, (0, 255, 0), -1)
            cv2.circle(img, (430, 30), 14, (0, 0, 255), -1)
            str1 = str(dt1 - dt2)
            cv2.putText(img, str1, (550, 69), cv2.FONT_HERSHEY_SIMPLEX, font_size, font_color, 1)
            cv2.putText(img, str1, (450, 30), cv2.FONT_HERSHEY_SIMPLEX, font_size, font_color, 1)
            redack = 0
        else:
            redack = 1
            redack1 = 1
            greenack = 0

# Function for finding the center of a rectangle
def find_center(x, y, w, h):
    x1 = int(w / 2)
    y1 = int(h / 2)
    cx = x + x1
    cy = y + y1
    return cx, cy

# Lane-wise counters
left_lane_count = 0
right_lane_count = 0

# LEFT lane vehicle type count
left_lane_types = [0, 0, 0, 0]

# RIGHT lane vehicle type count
right_lane_types = [0, 0, 0, 0]

# LEFT lane timing
left_speed_start = {}

# RIGHT lane timing
right_speed_start = {}

# Final speed storage
vehicle_speed = {}

green_time = 15

# LEFT lane average speed
left_total_speed = 0
left_speed_count = 0
left_average_speed = 0

# RIGHT lane average speed
right_total_speed = 0
right_speed_count = 0
right_average_speed = 0

def count_vehicle(box_id, img):

    global left_lane_count
    global right_lane_count

    global left_lane_types
    global right_lane_types

    global left_total_speed
    global left_speed_count
    global left_average_speed

    global right_total_speed
    global right_speed_count
    global right_average_speed
    
    x, y, w, h, id, index = box_id

    # Find center point
    center = find_center(x, y, w, h)
    ix, iy = center

    # ---------------- LEFT LANE COUNTING ----------------
    if ix < road_center_x:

        # Count only once
        if id not in left_lane_ids:

            # Vehicle crossed gate
            if iy > left_lane_gate_y:

                left_lane_ids.append(id)
                left_lane_count += 1

                # Store vehicle type count
                left_lane_types[index] += 1

    # ---------------- RIGHT LANE COUNTING ----------------
    else:

        # Count only once
        if id not in right_lane_ids:

            # Vehicle crossed gate
            if iy < right_lane_gate_y:

                right_lane_ids.append(id)
                right_lane_count += 1

                # Store vehicle type count
                right_lane_types[index] += 1

    # ---------------- LEFT LANE SPEED ----------------
    if ix < road_center_x:

        # Start timing at upper line
        if iy > speed_line_1 and id not in left_speed_start:

            left_speed_start[id] = time.time()

        # Stop timing at lower line
        if iy > speed_line_2:

            if id in left_speed_start and id not in vehicle_speed:

                time_taken = time.time() - left_speed_start[id]

                if time_taken > 0.5:

                    distance = 6

                    speed = (distance / time_taken) * 3.6

                    vehicle_speed[id] = round(speed, 2)

                    left_total_speed += speed
                    left_speed_count += 1

                    left_average_speed = left_total_speed / left_speed_count

    # ---------------- RIGHT LANE SPEED ----------------
    else:

        # Start timing at lower line
        if iy < speed_line_2 and id not in right_speed_start:

            right_speed_start[id] = time.time()

        # Stop timing at upper line
        if iy < speed_line_1:

            if id in right_speed_start and id not in vehicle_speed:

                time_taken = time.time() - right_speed_start[id]

                if time_taken > 0.5:

                    distance = 10

                    speed = (distance / time_taken) * 3.6

                    vehicle_speed[id] = round(speed, 2)

                    right_total_speed += speed
                    right_speed_count += 1

                    right_average_speed = right_total_speed / right_speed_count

    # Draw center point
    cv2.circle(img, center, 2, (0, 0, 255), -1)


# Function for calculating the speed of vehicle
def estimateSpeed(id):
    """
    Returns stored speed of a vehicle using tracker ID.
    If speed is not calculated yet, return 0.
    """
    
    if id in vehicle_speed:
        return vehicle_speed[id]
    
    return 0

# Function for finding the detected objects from the network output
def postProcess(outputs, img):
    height, width = img.shape[:2]
    boxes = []
    classIds = []
    confidence_scores = []
    detection = []
    for output in outputs:
        for det in output:
            scores = det[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if classId in required_class_index:
                if confidence > confThreshold:

                    w, h = int(det[2] * width), int(det[3] * height)
                    x, y = int((det[0] * width) - w / 2), int((det[1] * height) - h / 2)
                    boxes.append([x, y, w, h])
                    classIds.append(classId)
                    confidence_scores.append(float(confidence))

    # Apply Non-Max Suppression
    indices = cv2.dnn.NMSBoxes(boxes, confidence_scores, confThreshold, nmsThreshold)
    
    for i in indices.flatten():
        x, y, w, h = boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3]

        color = [int(c) for c in colors[classIds[i]]]
        # name = classNames[classIds[i]]
        # detected_classNames.append(name)
        
        # Draw bounding rectangle
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 1)
        detection.append([x, y, w, h, required_class_index.index(classIds[i])])

    # Update the tracker for each object
    boxes_ids = tracker.update(detection)
    density = len(boxes_ids)
    for box_id in boxes_ids:

        x, y, w, h, id, index = box_id

        # Count vehicles
        count_vehicle(box_id, img)

        # Get vehicle speed
        speed = estimateSpeed(id)

        # Get vehicle class name
        vehicle_name = classNames[required_class_index[index]]

        # Display speed
        if speed > 0:
            label = f'{vehicle_name.upper()} | {speed} Kmph'

            cv2.putText(
                img,
                label,
                (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

    return density


def realTime():
    while True:
        
        success, img = cap.read()
        if not success or img is None:
            break

        # Increase size for chnage in ouput window size
        img = cv2.resize(img, (1280, 720))
        ih, iw, channels = img.shape
        blob = cv2.dnn.blobFromImage(img, 1 / 255, (input_size, input_size), [0, 0, 0], 1, crop=False)

        # Set the input of the network
        net.setInput(blob)
        layersNames = net.getLayerNames()
        outputNames = [layersNames[i - 1] for i in net.getUnconnectedOutLayers()]
        
        # Feed data to the network
        outputs = net.forward(outputNames)

        # Find the objects from the network output
        den = postProcess(outputs, img)

        # Draw the crossing lines
        cv2.line(img, (500, 10), (560, 10), (0, 255, 0), 2)
        cv2.line(img, (500, 10), (500, 120), (0, 255, 0), 2)
        cv2.line(img, (560, 10), (560, 120), (0, 255, 0), 2)
        cv2.line(img, (500, 120), (560, 120), (0, 255, 0), 2)
        cv2.circle(img, (530, 30), 15, (0, 0, 0), 2)
        cv2.circle(img, (530, 65), 15, (0, 0, 0), 2)
        cv2.circle(img, (530, 100), 15, (0, 0, 0), 2)
        cv2.line(img, (400, 10), (460, 10), (0, 255, 0), 2)
        cv2.line(img, (400, 10), (400, 120), (0, 255, 0), 2)
        cv2.line(img, (460, 10), (460, 120), (0, 255, 0), 2)
        cv2.line(img, (400, 120), (460, 120), (0, 255, 0), 2)
        cv2.circle(img, (430, 30), 15, (0, 0, 0), 2)
        cv2.circle(img, (430, 65), 15, (0, 0, 0), 2)
        cv2.circle(img, (430, 100), 15, (0, 0, 0), 2)

        redLight(img)
        density = 0
        if 0 <= den <= 20:
            density = 5
        elif den <= 40:
            density = 10
        else:
            density = 15
        greenLight(img, density)

        # Vertical road divider
        cv2.line(
            img,
            (road_center_x, 0),
            (road_center_x, 720),
            (0, 255, 0),
            2
        )

        # ---------------- SPEED LINE ----------------
        
        cv2.line(img, (0, speed_line_1), (iw, speed_line_1), (0, 255, 255), 2)

        cv2.putText(
            img,
            'Speed Line 1',
            (20, speed_line_1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

        cv2.line(img, (0, speed_line_2), (iw, speed_line_2), (255, 255, 0), 2)

        cv2.putText(
            img,
            'Speed Line 2',
            (20, speed_line_2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            2
        )

        # ---------------- AVERAGE SPEED ----------------

        cv2.putText(
            img,
            f'Left Avg Speed: {round(left_average_speed, 2)} Kmph',
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            img,
            f'Right Avg Speed: {round(right_average_speed, 2)} Kmph',
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # ---------------- LANE COUNTING ----------------

        cv2.putText(
            img,
            f'Left Lane Count: {left_lane_count}',
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.putText(
            img,
            f'Right Lane Count: {right_lane_count}',
            (20, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # Show the frames
        cv2.imshow('Output', img)

        if cv2.waitKey(1) == ord('q'):
            break
        if cv2.getWindowProperty('Output', cv2.WND_PROP_VISIBLE) < 1:
            break

    # Write the vehicle counting information in a file and save it

    with open("data.csv", 'a', newline='') as f1:
        cwriter = csv.writer(f1)
        # Empty row for separation
        cwriter.writerow([])

        # Store video filename
        cwriter.writerow(['Video File', video_name])

        cwriter.writerow(['Left Lane Avg Speed', round(left_average_speed, 2)])
        cwriter.writerow(['Right Lane Avg Speed', round(right_average_speed, 2)])

        # Header
        cwriter.writerow(['Direction', 'Car', 'Motorbike', 'Bus', 'Truck'])

        # LEFT lane data
        left_data = ['Left Lane'] + left_lane_types
        cwriter.writerow(left_data)

        # RIGHT lane data
        right_data = ['Right Lane'] + right_lane_types
        cwriter.writerow(right_data)

    f1.close()
    
    # Finally realese the capture object and destroy all active windows
    cap.release()
    cv2.destroyAllWindows()




if __name__ == '__main__':
    realTime()
