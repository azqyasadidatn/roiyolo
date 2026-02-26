import cv2
from ultralytics import YOLO
import numpy as np

model = YOLO('modelrak3.pt')
cap = cv2.VideoCapture(0)

def is_bbox_stable(history, treshold, required_frames):
    if len(history) < required_frames:
        return False

    recent = history[-required_frames:]
    x1, y1, x2, y2 = zip(*recent)

    return (max(x1) - min(x1) < treshold and
            max(y1) - min(y1) < treshold and
            max(x2) - min(x2) < treshold and
            max(y2) - min(y2) < treshold)
def get_avg_bbox(history, num_frames): # rata2 posissi bbox
    recent= history[-num_frames:]
    x1= int(np.mean([bbox[0] for bbox in recent]))
    y1= int(np.mean([bbox[1] for bbox in recent]))
    x2= int(np.mean([bbox[2] for bbox in recent]))
    y2= int(np.mean([bbox[3] for bbox in recent]))
    return x1, y1, x2, y2

def calculate_drift(current_bbox, locked_bbox):
    if current_bbox is None or locked_bbox is None:
        return float('inf')  
    
    cx1, cy1, cx2, cy2 = current_bbox
    ax1, ay1, ax2, ay2 = locked_bbox

    #hitung drift untuk setiap sisi

    drift_x1 = abs(cx1 - ax1)
    drift_y1 = abs(cy1 - ay1)
    drift_x2 = abs(cx2 - ax2)
    drift_y2 = abs(cy2 - ay2)

    return drift_x1 + drift_y1 + drift_x2 + drift_y2 #max drift
def get_cell(cx, cy, grid_bounds):
    lx1, ly1, lx2, ly2 = grid_bounds
    if not (lx1 <= cx <= lx2 and ly1 <= cy <= ly2):
        return None, None
    cell_w = (lx2 - lx1) / 3
    cell_h = (ly2 - ly1) / 3
    col = int((cx - lx1) / cell_w)
    row = int((cy - ly1) / cell_h)

    if 0 <= row < 3 and 0 <= col < 3:
        return int(row), int(col)
    return None, None

cap.release()
cv2.destroyAllWindows()
