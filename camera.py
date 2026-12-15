import cv2
import numpy as np

class CameraMotion:
    def __init__(self):
        self.prev=None; self.mask=None; self.valid=False

    def step(self,frame,boxes):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        mask=np.full(gray.shape,255,np.uint8)
        for b in boxes:
            x,y,r,z=np.round(b).astype(int)
            cv2.rectangle(mask,(max(0,x-8),max(0,y-8)),(r+8,z+8),0,-1)
        M=np.eye(2,3); self.valid=False
        if self.prev is not None:
            p=cv2.goodFeaturesToTrack(self.prev,400,.01,8,mask=self.mask)
            if p is not None and len(p)>=20:
                q,st,_=cv2.calcOpticalFlowPyrLK(self.prev,gray,p,None)
                if q is not None:
                    good=st.ravel()==1
                    if good.sum()>=20:
                        a,inliers=cv2.estimateAffinePartial2D(p[good],q[good],method=cv2.RANSAC,ransacReprojThreshold=2.5)
                        if a is not None and inliers.sum()>=15 and inliers.mean()>=.55 and .85<np.linalg.norm(a[:,0])<1.15:
                            M=a; self.valid=True
        self.prev=gray; self.mask=mask
        return M
