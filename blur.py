import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

class FuzFaceV2:
    # зона для разных штук
    ZONES = {
        "all":[10,338,297,332,284,251,389,356,454,323,361,288,
               397,365,379,378,400,377,152,148,176,149,150,136,
               172,58,132,93,234,127,162,21,54,103,67,109],
        "eyes":[33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,
                362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398],
        "mouth":[61,146,91,181,84,17,314,405,320,307,324,308,415,310,311,312,
                 13,82,81,80,191,78,95,88,178,87,14,317,402,318,324,308],
        "nose":[1,2,98,327,326,2,97,326,49,209,129,98,64,240,99,20,60,75,4,5,6,195,197,419]
    }

    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=3, refine_landmarks=True,
            min_detection_confidence=0.7, min_tracking_confidence=0.5
        )
        self.on=True; self.pow=25; self.mode="gaussian"; self.zone="all"; self.dots=False
        self.fh=deque(maxlen=8); self.fps=deque(maxlen=30); self.lt=time.time()
        self.colors=[(0,255,0),(255,0,0),(0,0,255)]
        print("FuzFaceV2 ON. SPACE=TOGGLE 1/2=STR T=MODE P=ZONE L=DOTS ESC=OUT")

    # --------------- blur ----------------
    def zap(self,img):
        if self.mode=="gaussian":
            k=max(3,self.pow*2+1); return cv2.GaussianBlur(img,(k,k),0)
        elif self.mode=="pixelate":
            h,w=img.shape[:2]; s=cv2.resize(img,(w//8,h//8)); return cv2.resize(s,(w,h),cv2.INTER_NEAREST)
        elif self.mode=="mosaic":
            h,w=img.shape[:2]; bs=max(5,self.pow//2)
            for y in range(0,h,bs):
                for x in range(0,w,bs):
                    blk=img[y:y+bs,x:x+bs]; img[y:y+bs,x:x+bs]=np.mean(blk,axis=(0,1))
            return img
        elif self.mode=="blackout": return np.zeros_like(img)
        return img

    # --------------- mask ----------------
    def masko(self,lms,sh):
        h,w=sh[:2]; m=np.zeros((h,w),np.uint8)
        pts=[]
        for i in self.ZONES.get(self.zone,[]):
            if i<len(lms):
                x=int(lms[i].x*w); y=int(lms[i].y*h); pts.append([x,y])
        if pts:
            hull=cv2.convexHull(np.array(pts)); cv2.fillConvexPoly(m,hull,255)
            m=cv2.GaussianBlur(m,(15,15),0)
        return m

    # --------------- frame ----------------
    def framey(self,f):
        if not self.on: return f
        rgb=cv2.cvtColor(f,cv2.COLOR_BGR2RGB)
        res=self.mesh.process(rgb)
        cnt=0
        if res.multi_face_landmarks:
            for i,face in enumerate(res.multi_face_landmarks):
                cnt+=1
                m=self.masko(face.landmark,f.shape)
                if m.sum()>0:
                    b=self.zap(f.copy())
                    f=(1-m[:,:,None]/255.0)*f + (m[:,:,None]/255.0)*b
                    f=f.astype(np.uint8)
                if self.dots:
                    h,w=f.shape[:2]
                    for l in face.landmark:
                        x=int(l.x*w); y=int(l.y*h)
                        cv2.circle(f,(x,y),2,self.colors[i%3],-1)
        else:
            cv2.putText(f,"NO FACE",(50,80),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        return f,cnt

    # --------------- info ----------------
    def infoy(self,f,cnt):
        t=time.time(); self.fps.append(1/(t-self.lt)); self.lt=t
        fps=np.mean(self.fps) if self.fps else 0
        cv2.putText(f,f"ON:{self.on}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0) if self.on else (0,0,255),2)
        cv2.putText(f,f"M:{self.mode}",(20,70),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(f,f"P:{self.pow}",(20,100),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(f,f"ZONE:{self.zone}",(20,130),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
        cv2.putText(f,f"FACES:{cnt} FPS:{fps:.1f}",(20,160),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    # --------------- run ----------------
    def run(self):
        cap=cv2.VideoCapture(0)
        while True:
            r,f=cap.read()
            if not r: break
            f=cv2.flip(f,1)
            f,cnt=self.framey(f)
            self.infoy(f,cnt)
            cv2.imshow("FuzFaceV2",f)
            k=cv2.waitKey(1)&0xFF
            if k==27: break
            elif k==ord(' '): self.on=not self.on
            elif k==ord('1'): self.pow=min(50,self.pow+5)
            elif k==ord('2'): self.pow=max(5,self.pow-5)
            elif k==ord('t'):
                modes=["gaussian","pixelate","mosaic","blackout"]
                self.mode=modes[(modes.index(self.mode)+1)%len(modes)]
            elif k==ord('p'):
                zones=["all","eyes","mouth","nose"]
                self.zone=zones[(zones.index(self.zone)+1)%len(zones)]
            elif k==ord('l'): self.dots=not self.dots
        cap.release(); cv2.destroyAllWindows()

if __name__=="__main__":
    FuzFaceV2().run()

