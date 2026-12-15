import argparse,time,csv
import cv2,numpy as np
from ultralytics import YOLO
from tracker import Tracker,iou
from camera import CameraMotion

def detect(model,frame,tiles):
    h,w=frame.shape[:2]; regions=[(0,0,w,h)]
    if tiles: regions += [(x,y,min(x+768,w),min(y+432,h)) for x in (0,512) for y in (0,288)]
    candidates=[]
    for x,y,r,b in regions:
        result=model.predict(frame[y:b,x:r],imgsz=960,conf=.20,classes=[1,3],verbose=False)[0]
        for box,score,cls in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),result.boxes.cls.cpu().numpy()):
            box=box+np.array([x,y,x,y]); candidates.append((box,float(score),int(cls)))
    keep=[]
    for box,score,cls in sorted(candidates,key=lambda v:-v[1]):
        if any(c==cls and iou(box,b)>.45 for b,_,c in keep): continue
        keep.append((box,score,cls))
    out=[]
    for box,score,cls in keep:
        x,y,r,b=np.round(box).astype(int); crop=frame[max(y,0):min(b,h),max(x,0):min(r,w)]
        if not crop.size: continue
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV); f=cv2.calcHist([hsv],[0,1],None,[12,8],[0,180,0,256]).ravel(); f/=max(f.sum(),1); out.append((box,f,cls,score))
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('video'); p.add_argument('--weights',default='yolo11s.pt'); p.add_argument('--output',default='tracked.mp4'); p.add_argument('--no-tiles',action='store_true'); p.add_argument('--no-camera',action='store_true'); p.add_argument('--high',type=float,default=.45); a=p.parse_args(); cap=cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise ValueError('Cannot open video')
    if abs(cap.get(cv2.CAP_PROP_FPS)-10)>.05 or int(cap.get(3))!=1280 or int(cap.get(4))!=720: raise ValueError('Prepare 1280x720 10 FPS input first')
    model=YOLO(a.weights); tracker=Tracker(high=a.high); camera=CameraMotion(); writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,720)); n=0; start=time.perf_counter()
    if not writer.isOpened(): raise RuntimeError('Cannot open output video')
    with open(a.output+'.csv','w',newline='') as f:
        log=csv.writer(f); log.writerow(['frame','id','x1','y1','x2','y2'])
        while True:
            ok,frame=cap.read()
            if not ok: break
            n+=1
            detections=detect(model,frame,not a.no_tiles)
            M=None if a.no_camera else camera.step(frame,[d[0] for d in detections])
            for t in tracker.step(detections,M):
                x,y,r,b=np.round(t.box()).astype(int); log.writerow([n,t.id,x,y,r,b]); cv2.rectangle(frame,(x,y),(r,b),(0,255,0),2); cv2.putText(frame,str(t.id),(x,max(12,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
            writer.write(frame)
    cap.release(); writer.release(); print(f'Frames: {n}; end-to-end FPS: {n/max(time.perf_counter()-start,1e-9):.2f}');
    if n<300: print('WARNING: clip shorter than assignment minimum')
if __name__=='__main__': main()
