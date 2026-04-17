import cv2
from ultralytics import YOLO

model=YOLO("yolov8n.pt")
cap=cv2.VideoCapture(0)
while True:
    ret,frame=cap.read()
    if not ret:
        break
    results=model(frame,classes=[0],conf=0.5)
    for r in results:
        boxes=r.boxes
        for box in boxes:
            x1,y1,x2,y2=box.xyxy[0]
            x1,y1,x2,y2=int(x1),int(y1),int(x2),int(y2)
            conf=box.conf[0]
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),3)
        cv2.imshow("KFL",frame)
    if cv2.waitKey(1)&0XFF==ord("q"):
        break
cap.release()
cv2.destroyAllWindows()