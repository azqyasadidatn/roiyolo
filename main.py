from ultralytics import YOLO
import cv2
import numpy as np
import torch
import torch.nn.functional as F

#model dengan lebel here
model = YOLO('rakmodeltrain2.pt')
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


conf_threshold = 0.5
min_confidance = 0.8
stability_threshold = 20
stability_frames = 10

bbox_history = []
grid_bounds = None
cell_w = 0
cell_h = 0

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
    # x1= int(np.mean([bbox[0] for bbox in recent]))
    # y1= int(np.mean([bbox[1] for bbox in recent]))
    # x2= int(np.mean([bbox[2] for bbox in recent]))
    # y2= int(np.mean([bbox[3] for bbox in recent]))
    return tuple(int(np.mean([bbox[i] for bbox in recent])) for i in range(4))

def proses_cnn(img):
    img = cv2.resize(img, (64, 64))
    img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    img = img / 255.0
    torch_img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    return torch_img


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame")
        break
    results = model(frame, conf= conf_threshold, verbose= False)

    here_bbox = None
    Markers = []

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            class_id = model.names[int(box.cls[0])].lower()
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if class_id == 'here' and conf > min_confidance:
                here_bbox = (x1, y1, x2, y2)
                here_confidance = conf
            
    if here_bbox and here_confidance >= min_confidance:
        bbox_history.append(here_bbox)

        if len(bbox_history) > stability_frames:
            bbox_history.pop(0)
            if grid_bounds is None:
                    if is_bbox_stable(bbox_history, stability_threshold, stability_frames):
                        grid_bounds = get_avg_bbox(bbox_history,stability_frames)
                        lx1, ly1, lx2, ly2 = grid_bounds
                        cell_w = (lx2 - lx1) / 3
                        cell_h = (ly2 - ly1) / 3
                        print ("Grid ditetapkan:", grid_bounds)
    grid = [["0"] * 3 for _ in range(3)]

    if grid_bounds: 
        lx1, ly1, lx2, ly2 = grid_bounds
        for z in range(3):
            for w in range(3):      #loop untuj cek roi grid nya
                x1 = lx1 + w * cell_w
                y1 = ly1 + z * cell_h
                x2 = lx1 + (w + 1) * cell_w
                y2 = ly1 + (z + 1) * cell_h

                cell_img = frame[y1:y2, x1:x2]
                if cell_img.size == 0:
                    continue

                inp = proses_cnn(cell_img) #input ke cnn
                with torch.no_grad():
                    output = cnn_model(inp) #cnn modelnya
                    pred = torch.argmax(F.softmax(output, dim=1)).item()
                if pred == 1: # misal label 1 untuk marker
                    grid[z][w] = "B" 
                elif pred == 2: 
                    grid[z][w] = "R"

        #Visualisasi Grid
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 255, 0), 2)
        for q in range(1,3):
            cv2.line(frame,(lx1 + q*cell_w, ly1), (lx1 + q*cell_w, ly2))
            cv2.line(frame,(lx1, ly1 + q*cell_h), (lx2, ly1 + q*cell_h))
        for y in range(3):
            for a in range(3):
                px = lx1 + a*cell_w + cell_w//2 + 10
                py = ly1 + y*cell_h + cell_h//2 - 10 
                cv2.putText(frame, grid[y][a], (px, py), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        print(grid)
    cv2.imshow('Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if cv2.getWindowProperty('Detection', cv2.WND_PROP_VISIBLE) < 1:
        break
    
cap.release()
cv2.destroyAllWindows()