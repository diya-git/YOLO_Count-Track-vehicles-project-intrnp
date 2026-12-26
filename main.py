import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open video
video = cv2.VideoCapture("videos/traffic.mp4")

if not video.isOpened():
    print("ERROR: Could not open the video.")
    exit()

print("Video opened successfully!")

# Get original video dimensions
original_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
original_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Original width :", original_width)
print("Original height:", original_height)

# Display size
display_width = 1000
display_height = 600

# --------------------------------------------------
# COUNTING LINES
# --------------------------------------------------

UPPER_LINE_RATIO = 0.45
LOWER_LINE_RATIO = 0.70

UPPER_LINE_Y = int(original_height * UPPER_LINE_RATIO)
LOWER_LINE_Y = int(original_height * LOWER_LINE_RATIO)

print("Upper line:", UPPER_LINE_Y)
print("Lower line:", LOWER_LINE_Y)

# --------------------------------------------------
# TRACKING DATA
# --------------------------------------------------

# Previous center Y position
previous_positions = {}

# Previous zone of each vehicle
previous_zones = {}

# IDs that have already been counted
counted_ids = set()

# Counts
up_count = 0
down_count = 0


# --------------------------------------------------
# FUNCTION TO DETERMINE VEHICLE ZONE
# --------------------------------------------------

def get_zone(y):

    if y < UPPER_LINE_Y:
        return "ABOVE"

    elif y > LOWER_LINE_Y:
        return "BELOW"

    else:
        return "BETWEEN"


# --------------------------------------------------
# MAIN LOOP
# --------------------------------------------------

while True:

    success, frame = video.read()

    if not success:
        print("Video finished.")
        break

    # YOLO tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[2, 3, 5, 7],
        conf=0.25,
        verbose=False
    )

    boxes = results[0].boxes

    # Draw counting lines

    cv2.line(
        frame,
        (0, UPPER_LINE_Y),
        (original_width, UPPER_LINE_Y),
        (0, 255, 0),
        3
    )

    cv2.line(
        frame,
        (0, LOWER_LINE_Y),
        (original_width, LOWER_LINE_Y),
        (0, 0, 255),
        3
    )

    # Labels

    cv2.putText(
        frame,
        "UPPER LINE",
        (20, max(30, UPPER_LINE_Y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "LOWER LINE",
        (20, max(30, LOWER_LINE_Y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    # --------------------------------------------------
    # VEHICLES DETECTED
    # --------------------------------------------------

    if boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()

        for track_id, box in zip(track_ids, coordinates):

            x1, y1, x2, y2 = box

            # Center of vehicle
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Current zone
            current_zone = get_zone(center_y)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (255, 0, 0),
                2
            )

            # Draw center
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 255, 255),
                -1
            )

            # ID
            cv2.putText(
                frame,
                f"ID: {track_id}",
                (int(x1), max(25, int(y1) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # Zone text
            cv2.putText(
                frame,
                current_zone,
                (center_x + 10, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

            # --------------------------------------------------
            # FIRST TIME SEEING THIS VEHICLE
            # --------------------------------------------------

            if track_id not in previous_zones:

                previous_zones[track_id] = current_zone
                previous_positions[track_id] = center_y

                continue

            previous_zone = previous_zones[track_id]
            previous_y = previous_positions[track_id]

            # --------------------------------------------------
            # DOWN MOVEMENT
            #
            # ABOVE -> BETWEEN -> BELOW
            # --------------------------------------------------

            down_movement = False

            if previous_zone == "ABOVE" and current_zone == "BELOW":
                down_movement = True

            elif (
                previous_zone == "BETWEEN"
                and current_zone == "BELOW"
            ):
                # Vehicle is moving downward
                if previous_y < center_y:
                    down_movement = True

            elif (
                previous_zone == "ABOVE"
                and current_zone == "BETWEEN"
            ):
                # Vehicle has entered the middle area.
                # Don't count yet.
                pass

            # --------------------------------------------------
            # UP MOVEMENT
            #
            # BELOW -> BETWEEN -> ABOVE
            # --------------------------------------------------

            up_movement = False

            if previous_zone == "BELOW" and current_zone == "ABOVE":
                up_movement = True

            elif (
                previous_zone == "BETWEEN"
                and current_zone == "ABOVE"
            ):
                # Vehicle is moving upward
                if previous_y > center_y:
                    up_movement = True

            elif (
                previous_zone == "BELOW"
                and current_zone == "BETWEEN"
            ):
                # Vehicle has entered the middle area.
                # Don't count yet.
                pass

            # --------------------------------------------------
            # COUNT DOWN
            # --------------------------------------------------

            if down_movement and track_id not in counted_ids:

                down_count += 1
                counted_ids.add(track_id)

                print(
                    f"ID {track_id}: DOWN COUNT +1 "
                    f"(Total Down = {down_count})"
                )

            # --------------------------------------------------
            # COUNT UP
            # --------------------------------------------------

            if up_movement and track_id not in counted_ids:

                up_count += 1
                counted_ids.add(track_id)

                print(
                    f"ID {track_id}: UP COUNT +1 "
                    f"(Total Up = {up_count})"
                )

            # Update position and zone

            previous_positions[track_id] = center_y
            previous_zones[track_id] = current_zone

    # --------------------------------------------------
    # DISPLAY COUNTS
    # --------------------------------------------------

    total_count = up_count + down_count

    cv2.putText(
        frame,
        f"UP COUNT: {up_count}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"DOWN COUNT: {down_count}",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"TOTAL: {total_count}",
        (20, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    # Resize for display
    frame = cv2.resize(
        frame,
        (display_width, display_height)
    )

    cv2.imshow(
        "YOLO Vehicle Counting",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------


video.release()
cv2.destroyAllWindows()

print()
print("========================================")
print("           FINAL RESULTS")
print("========================================")
print("UP COUNT   :", up_count)
print("DOWN COUNT :", down_count)
print("TOTAL      :", up_count + down_count)
print("========================================")
