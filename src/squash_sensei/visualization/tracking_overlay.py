"""Draw tracked boxes onto frames (visual check only; source frames are not modified on disk).

Input: video, player_tracks.csv, frame indices. Output: PNG montage or annotated MP4.
Boxes are drawn in original pixel coordinates; colour is a function of track_id.
Boxes with height < min_h are drawn thin grey (treated as non-players such as spectators).
"""
from __future__ import annotations
import cv2, numpy as np, pandas as pd
from ..ingestion.video_loader import VideoSource

def _col(tid:int): 
    rng=np.random.RandomState(tid*7919%2**31); return tuple(int(v) for v in rng.randint(60,255,3))

def draw(frame, rows, min_h=0):
    out=frame.copy()
    for r in rows.itertuples():
        x1,y1,x2,y2=map(int,(r.x1,r.y1,r.x2,r.y2))
        if y2-y1<min_h: cv2.rectangle(out,(x1,y1),(x2,y2),(140,140,140),1); continue
        c=_col(int(r.track_id)); cv2.rectangle(out,(x1,y1),(x2,y2),c,3)
        cv2.putText(out,f"id{int(r.track_id)} {r.confidence:.2f}",(x1,max(15,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,0.9,c,2)
    return out

def montage(video, tracks_csv, frames, out_png, min_h=200, crop=(300,380,1500,1100), width=600, cols=3):
    d=pd.read_csv(tracks_csv); want=set(frames); tiles={}
    with VideoSource(video) as s:
        for i,f in s.iter_frames(0,max(frames)+1):
            if i in want:
                im=draw(f,d[d.frame==i],min_h)[crop[1]:crop[3],crop[0]:crop[2]]
                im=cv2.resize(im,(width,int(im.shape[0]*width/im.shape[1])))
                cv2.putText(im,f"frame {i}",(8,26),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2); tiles[i]=im
    ims=[tiles[i] for i in frames if i in tiles]
    while len(ims)%cols: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(out_png),np.vstack([np.hstack(ims[k:k+cols]) for k in range(0,len(ims),cols)]))
