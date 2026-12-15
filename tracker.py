import numpy as np
from scipy.optimize import linear_sum_assignment

def iou(a,b):
    inter=np.prod(np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0))
    return inter/max(1e-6,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)

def measurement(b): return np.r_[(b[:2]+b[2:])/2,b[2:]-b[:2]]

class Track:
    def __init__(self,ident,b,f,c):
        self.id=ident; self.cls=c; self.x=np.r_[measurement(b),np.zeros(4)]; self.P=np.diag([16.,16,16,16,400,400,100,100]); self.feat=f.copy(); self.hits=1; self.missed=0; self.history=[self.x[:2].copy()]; self.moving=False
    def box(self):
        s=np.maximum(self.x[2:4],2)/2; return np.r_[self.x[:2]-s,self.x[:2]+s]
    def predict(self,M):
        A=M[:,:2]; self.x[:2]=A@self.x[:2]+M[:,2]; self.x[4:6]=A@self.x[4:6]; scale=np.sqrt(abs(np.linalg.det(A))); self.x[2:4]*=scale; self.x[6:8]*=scale
        self.history=[A@p+M[:,2] for p in self.history]
        J=np.eye(8); J[:2,:2]=A; J[4:6,4:6]=A; J[2:4,2:4]*=scale; J[6:8,6:8]*=scale
        F=np.eye(8); F[:4,4:]=np.eye(4); self.x=F@self.x; q=np.clip(2+.12*np.linalg.norm(self.x[4:6])+.04*np.mean(self.x[2:4]),3,25); self.P=F@J@self.P@J.T@F.T+np.diag([q*q,q*q,9,9,q*q,q*q,9,9]); self.missed+=1
    def update(self,b,f):
        H=np.eye(8)[:4]; R=np.diag([9.,9,16,16]); z=measurement(b); K=np.linalg.solve(H@self.P@H.T+R,H@self.P).T; self.x+=K@(z-H@self.x); A=np.eye(8)-K@H; self.P=A@self.P@A.T+K@R@K.T; self.x[2:4]=np.maximum(self.x[2:4],2); self.hits+=1; self.missed=0; self.feat=.85*self.feat+.15*f; self.history=(self.history+[z[:2]])[-8:]
        if len(self.history)>=4:
            delta=np.linalg.norm(self.history[-1]-self.history[0]); threshold=max(5,.2*np.linalg.norm(self.x[2:4])); self.moving=delta>threshold*(.55 if self.moving else 1)

class Tracker:
    def __init__(self,max_age=12,high=.45,low=.20,min_hits=4): self.tracks=[]; self.next_id=1; self.max_age=max_age; self.high=high; self.low=low; self.min_hits=min_hits
    def step(self,detections,M=None):
        M=np.array([[1.,0,0],[0,1,0]]) if M is None else M
        ds=[(*d,1.) if len(d)==3 else d for d in detections]
        for t in self.tracks: t.predict(M)
        remaining=set(range(len(self.tracks))); used=set()
        def associate(indices,gate):
            rows=sorted(remaining); cols=sorted(indices); cost=np.full((len(rows),len(cols)),1e6)
            for i,k in enumerate(rows):
                t=self.tracks[k]
                for j,l in enumerate(cols):
                    b,f,c,s=ds[l]; z=measurement(b); d=z[:2]-t.x[:2]; m=float(d@np.linalg.solve(t.P[:2,:2]+9*np.eye(2),d)); size=np.linalg.norm(np.log(np.maximum(z[2:],2)/np.maximum(t.x[2:4],2)))
                    if c!=t.cls or m>gate or size>1.3: continue
                    if np.linalg.norm(d)>max(35,2*np.linalg.norm(t.x[4:6])*t.missed+2*np.linalg.norm(t.x[2:4])): continue
                    app=np.clip(1-np.dot(t.feat,f)/max(1e-8,np.linalg.norm(t.feat)*np.linalg.norm(f)),0,1); wa=.08 if min(z[2:])<40 else .22; wi=.08 if np.linalg.norm(t.x[4:6])>min(z[2:]) else .18
                    cost[i,j]=( .85-wa-wi)*m/gate+wi*(1-iou(t.box(),b))+wa*app+.15*min(size,1)
            if cost.size:
                rr,cc=linear_sum_assignment(cost)
                for i,j in zip(rr,cc):
                    if cost[i,j]<.75:
                        k,l=rows[i],cols[j]; self.tracks[k].update(*ds[l][:2]); remaining.remove(k); used.add(l)
        associate([j for j,d in enumerate(ds) if d[3]>=self.high],25)
        associate([j for j,d in enumerate(ds) if self.low<=d[3]<self.high],16)
        self.tracks=[t for t in self.tracks if t.missed<= (self.max_age if t.hits>=self.min_hits else 2)]
        for j,(b,f,c,s) in enumerate(ds):
            if j in used or s<self.high: continue
            if any(t.missed==0 and t.cls==c and iou(t.box(),b)>.55 for t in self.tracks): continue
            self.tracks.append(Track(self.next_id,b,f,c)); self.next_id+=1
        return [t for t in self.tracks if t.hits>=self.min_hits and t.moving and t.missed==0]
