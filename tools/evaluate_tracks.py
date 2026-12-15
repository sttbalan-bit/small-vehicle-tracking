"""Evaluate 1-based-frame AMAT CSV against MANUALLY verified ground truth.
Ground truth columns: frame,id,x1,y1,x2,y2,moving
Prediction columns: frame,id,x1,y1,x2,y2
"""
import argparse,csv,json
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

def read(path,gt=False):
    data=defaultdict(list)
    with open(path,newline='',encoding="utf-8-sig") as f:
        reader=csv.DictReader(f)
        columns={"frame","id","x1","y1","x2","y2"}|({"moving"} if gt else set())
        if not columns.issubset(reader.fieldnames or []):raise ValueError("Missing columns: "+str(columns))
        for r in reader:
            if gt and int(r["moving"])!=1:continue
            b=np.array([float(r[k]) for k in ("x1","y1","x2","y2")])
            if b[2]<=b[0] or b[3]<=b[1]:raise ValueError("Invalid box")
            fr=int(r["frame"]);ident=str(r["id"])
            if fr<1 or any(i==ident for i,_ in data[fr]):raise ValueError("Bad frame/duplicate ID")
            data[fr].append((ident,b))
    return data

def iou(a,b):
    d=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    overlap=np.prod(d)
    return overlap/max(1.e-12,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-overlap)

def evaluate(gt,pred,frames=300,threshold=.5):
    if not (0<threshold<=1):raise ValueError("Invalid threshold")
    if max([0,*gt.keys(),*pred.keys()])>frames:raise ValueError("Input exceeds frame count")
    ng=sum(map(len,gt.values()));npred=sum(map(len,pred.values()))
    pairs=defaultdict(int);last={};matches=sw=small=small_match=0
    for fr in range(1,frames+1):
        g=gt.get(fr,[]);p=pred.get(fr,[])
        small+=sum((b[2]-b[0]<40 and b[3]-b[1]<40) for _,b in g)
        if not g or not p:continue
        n,m=len(g),len(p);BIG=1e6
        cost=np.full((n+m,n+m),BIG)
        observed=np.array([[iou(a,b) for _,b in p] for _,a in g])
        cost[:n,:m]=np.where(observed>=threshold,1-observed,BIG)
        cost[:n,m:]=np.where(np.eye(n,dtype=bool),.5,BIG)
        cost[n:,:m]=np.where(np.eye(m,dtype=bool),.5,BIG)
        cost[n:,m:]=0
        rr,cc=linear_sum_assignment(cost)
        for i,j in zip(rr,cc):
            if i>=n or j>=m or cost[i,j]>=BIG:continue
            gid,box=g[i];pid,_=p[j]
            pairs[(gid,pid)]+=1;matches+=1
            if box[2]-box[0]<40 and box[3]-box[1]<40:small_match+=1
            if gid in last and last[gid]!=pid:sw+=1
            last[gid]=pid
    gids=sorted({i for rows in gt.values() for i,_ in rows});pids=sorted({i for rows in pred.values() for i,_ in rows})
    idtp=0
    if gids and pids:
        freq=np.array([[pairs[(a,b)] for b in pids] for a in gids])
        x,y=linear_sum_assignment(-freq);idtp=int(freq[x,y].sum())
    return {"GT_objects":ng,"predictions":npred,"FP":npred-matches,"FN":ng-matches,
      "ID_switches":sw,"precision":round(matches/npred,5) if npred else None,
      "recall":round(matches/ng,5) if ng else None,
      "IDF1":round(2*idtp/(ng+npred),5) if ng+npred else None,
      "MOTA":round(1-(ng-matches+npred-matches+sw)/ng,5) if ng else None,
      "small_GT_objects":small,"small_recall":round(small_match/small,5) if small else None,
      "warning":"No HOTA; ground truth must be independently human verified."}

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--gt",required=True);a.add_argument("--pred",required=True)
    a.add_argument("--frames",type=int,default=300);a.add_argument("--iou",type=float,default=.5)
    v=a.parse_args();gt=read(v.gt,True);pred=read(v.pred)
    if not gt:raise SystemExit("No verified moving-object GT; refusing metric claim.")
    print(json.dumps(evaluate(gt,pred,v.frames,v.iou),indent=2))
