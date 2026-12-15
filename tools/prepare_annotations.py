"""Export 1-based video frames and EMPTY manual annotation CSV template.
Label every frame for full-video tracking accuracy. Predictions are NOT ground truth.
"""
import argparse,csv,os
import cv2
def main():
    p=argparse.ArgumentParser()
    p.add_argument('video');p.add_argument('--out',default='annotation_review')
    p.add_argument('--step',type=int,default=1);a=p.parse_args()
    if a.step<1:raise ValueError('step must be positive')
    os.makedirs(a.out,exist_ok=True)
    capture=cv2.VideoCapture(a.video)
    if not capture.isOpened():raise ValueError('Unable to open video')
    frame=0;count=0
    with open(os.path.join(a.out,'ground_truth_EMPTY.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','id','x1','y1','x2','y2','moving'])
        while True:
            ok,img=capture.read()
            if not ok:break
            frame+=1
            if (frame-1)%a.step:continue
            cv2.imwrite(os.path.join(a.out,f'frame_{frame:04d}.jpg'),img)
            count+=1
    capture.release()
    print(f'Exported {count} of {frame} frames.')
    print('Manually label every moving and stationary two-wheeler (moving=1 or 0), with stable IDs.')
    if a.step!=1:print('Sampled frames are for review only, NOT a full benchmark.')
if __name__=='__main__':main()
