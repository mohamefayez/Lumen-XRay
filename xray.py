from pathlib import Path
import sys, time, math
import numpy as np
import cv2 as cv
import mediapipe as mp
from skull3d import Skull
from arms3d import Arms
from gesture import classify

ROOT = Path(__file__).resolve().parent
W,H = 1280,720
WHITE=(255,239,248)
MINT=(211,255,137)
AA=cv.LINE_AA
def pt(p):
    return int(p[0]),int(p[1])
def line(im,a,b,c=WHITE,t=1):
    cv.line(im,pt(a),pt(b),c,t,AA)
def label(im,s,x,y,c=WHITE,k=.44):
    cv.putText(im,s,(int(x),int(y)),cv.FONT_HERSHEY_SIMPLEX,k,c,1,AA)
def length(v):
    return float(np.linalg.norm(v))

class Windows:
    def __init__(self):
        self.boxes=[]
        self.action=None
        self.owner=None
    def start(self,p,owner):
        if self.action: return
        x,y=pt(p)
        self.owner=owner
        for i in reversed(range(len(self.boxes))):
            a,b,c,d=self.boxes[i]
            if a-12<=x<=c+12 and b-12<=y<=d+12:
                self.boxes.append(self.boxes.pop(i))
                if min(abs(x-a),abs(x-c))<21 and min(abs(y-b),abs(y-d))<21:
                    self.action=('size',c if x<(a+c)/2 else a,d if y<(b+d)/2 else b)
                else:
                    self.action=('move',x-a,y-b,c-a,d-b)
                return
        self.boxes.append((x,y,x,y))
        self.action=('size',x,y)
    def drag(self,p):
        if not self.action: return
        x,y=pt(np.clip(p,(0,0),(W-1,H-1)))
        mode,a,b,*rest=self.action
        if mode=='size':
            self.boxes[-1]=(min(x,a),min(y,b),max(x,a),max(y,b))
        else:
            w,h=rest
            x=max(0,min(x-a,W-1-w))
            y=max(0,min(y-b,H-1-h))
            self.boxes[-1]=(x,y,x+w,y+h)
    def end(self):
        if self.action:
            a,b,c,d=self.boxes[-1]
            if c-a<25 or d-b<20: self.boxes.pop()
        self.owner=self.action=None
    def mouse(self,event,x,y,flags,param):
        if event==cv.EVENT_RBUTTONDOWN:
            self.end()
            if self.boxes: self.boxes.pop()
        if event==cv.EVENT_LBUTTONDOWN: self.start((x,y),'mouse')
        if self.owner=='mouse':
            self.drag((x,y))
            if event==cv.EVENT_LBUTTONUP: self.end()

def shape(im,points,fill=58,edge=220):
    pts=np.int32(points)
    cv.fillPoly(im,[pts],fill,AA)
    cv.polylines(im,[pts],True,edge,1,AA)

def hand(im,p):
    span=max(length(p[5]-p[17]),.75*length(p[0]-p[9]))
    for i in [1,5,9,13,17]:
        root=p[0]*.76+p[i]*.24
        for j in range(i,i+4):
            a=root if j==i else p[j-1]
            v=p[j]-a
            u=v/max(1,length(v))
            r=max(2,span*(.082 if j==i else .063)*(1-.07*(j-i)))
            n=np.array([-u[1],u[0]])*r
            profile=[(.04,.48),(.10,1),(.2,.88),(.36,.56),(.69,.52),(.85,.88),(.92,.94),(.97,.55)]
            shape(im,[a+t*v+s*z*n for s in [1,-1] for t,z in profile[::s]],54,165)
            line(im,a+.2*v+n*.25,a+.8*v+n*.22,146)
            for t in [.15,.85]:
                line(im,a+t*v-.6*n,a+t*v+.6*n,167)
        cv.circle(im,pt(root),int(span*.07),190,1,AA)

def landmarks(view,f,boxes):
    guide=view.copy()
    for a,b in [(33,263),(10,152),(61,291)]:
        line(guide,f[a],f[b],(179,163,185))
    for i in [33,263,10,152,61,291,1,234,454]:
        cv.rectangle(guide,pt(f[i]-3),pt(f[i]+3),WHITE,1,AA)
    for a,b,c,d in boxes:
        guide[b:d+1,a:c+1]=view[b:d+1,a:c+1]
    view[:]=guide

def tracker(kind):
    vis=mp.tasks.vision
    cls=getattr(vis,kind+'Landmarker')
    opts=getattr(vis,kind+'LandmarkerOptions')
    base=mp.tasks.BaseOptions(model_asset_buffer=(ROOT/(kind.lower()+'.task')).read_bytes())
    options={
        'Hand': dict(num_hands=2,min_hand_detection_confidence=.38,min_hand_presence_confidence=.4),
        'Pose': dict(num_poses=1,min_pose_detection_confidence=.38,min_pose_presence_confidence=.38),
        'Face': dict(output_facial_transformation_matrixes=True,min_face_detection_confidence=.35,min_face_presence_confidence=.35),
    }
    return cls.create_from_options(opts(base_options=base,running_mode=vis.RunningMode.VIDEO,**options[kind]))

def coords(points):
    return np.array([(p.x*W,p.y*H) for p in points])

def soften_face(view,boxes,f):
    """Attenuate the live image under the projected skull, leaving the scan boundary sharp."""
    eye=(f[33]+f[263])*.5
    half=max(12.,length(f[33]-f[263]))
    down=f[152,:2]-eye[:2]
    height=max(length(down),1.)
    down/=height
    hull=cv.convexHull(np.int32(f[:468,:2]))
    x,y,w,h=cv.boundingRect(hull)
    margin=int(half*.2)
    x0,y0=max(x-margin,0),max(y-2*margin,0)
    x1,y1=min(x+w+margin,W),min(y+h+margin,H)
    if x1<=x0 or y1<=y0: return
    roi=view[y0:y1,x0:x1]
    rh,rw=roi.shape[:2]
    cut=np.zeros((rh,rw),np.uint8)
    for a,b,c,d in boxes:
        cv.rectangle(cut,(a-x0,b-y0),(c-x0,d-y0),255,-1)
    if not cv.countNonZero(cut): return
    # Feather the cheek and chin outline at a quarter of the camera resolution.
    sw,sh=max(2,rw//4),max(2,rh//4)
    matte=np.zeros((sh,sw),np.uint8)
    local=(hull.reshape(-1,2)-[x0,y0])*[sw/rw,sh/rh]
    cv.fillConvexPoly(matte,np.rint(local).astype('i'),255,cv.LINE_AA)
    matte=cv.GaussianBlur(matte,(0,0),max(.85,half*.015))
    yy,xx=np.ogrid[:sh,:sw]
    depth=((xx*rw/sw+x0-eye[0])*down[0]+(yy*rh/sh+y0-eye[1])*down[1])/height
    # Retain some hair and forehead texture. Suppress eyes, lips and skin colour.
    opacity=np.clip((depth+.53)/.43,0.,1.)
    opacity=.24+.71*opacity*opacity*(3.-2.*opacity)
    alpha=cv.resize((matte*opacity).astype(np.uint8),(rw,rh))
    cv.bitwise_and(alpha,cut,dst=alpha)
    low=cv.resize(roi,(sw,sh),interpolation=cv.INTER_AREA)
    low=cv.GaussianBlur(low,(0,0),max(1.,half*.029))
    luma=cv.cvtColor(low,cv.COLOR_BGR2GRAY)
    base=cv.convertScaleAbs(luma,alpha=.25,beta=17)
    under=cv.merge((cv.add(base,19),cv.add(base,3),cv.add(base,12)))
    under=cv.resize(under,(rw,rh))
    a3=cv.merge([alpha]*3)
    cv.add(cv.multiply(roi,cv.bitwise_not(a3),scale=1/255.),
           cv.multiply(under,a3,scale=1/255.),dst=roi)


def frame(view,boxes,im,stats):
    mask=np.zeros_like(im)
    for a,b,c,d in boxes:
        cv.rectangle(mask,(a,b),(c,d),255,-1)
    if boxes:
        # Reduce camera highlights behind the scan without changing the background.
        halo=cv.GaussianBlur(im,(21,21),5)
        shade=cv.bitwise_and(cv.convertScaleAbs(halo,alpha=.56),mask)
        view[:]=cv.subtract(view,cv.merge([shade,shade,shade]))
        glow=cv.GaussianBlur(im,(9,9),1.7)
        light=cv.addWeighted(im,1.28,glow,.58,0)
        light=cv.bitwise_and(light,mask)
        view[:]=cv.add(view,cv.merge((light,cv.convertScaleAbs(light,alpha=.84),cv.convertScaleAbs(light,alpha=.94))))
    for i,(a,b,c,d) in enumerate(boxes):
        col=MINT if i==len(boxes)-1 else WHITE
        cv.rectangle(view,(a,b),(c,d),(155,141,155),1,AA)
        for x,s in [(a,1),(c,-1)]:
            for y,t in [(b,1),(d,-1)]:
                line(view,(x,y),(x+16*s,y),col,2)
                line(view,(x,y),(x,y+16*t),col,2)
            for y in range(b+12,d,12): line(view,(x,y),(x+4*s,y))
        for x in range(a+12,c,12):
            line(view,(x,b),(x,b+4))
            line(view,(x,d),(x,d-4))
        if i==len(boxes)-1:
            for j,msg in enumerate([f'{c-a} x {d-b}']+stats):
                label(view,msg,c+10 if c<W-125 else max(4,a-119),min(b,H-105)+16+j*18,WHITE,.42)

class Scanner:
    def __init__(self):
        self.win=Windows()
        self.last=None
        self.missing=0
        self.count=0
        self.enabled=True
        self.face_cache=None
        self.seen=-1000
        self.skull=Skull()
        self.arms=Arms(self.skull.ctx,W,H)
    def cancel_drag(self):
        if self.win.owner=='hand':
            self.win.end()
        self.count=0
        self.last=None
        self.missing=0
    def process(self,img,face,hands,stamp,pose):
        view=cv.resize(img,(W,H))
        small=cv.resize(view,(768,432))
        rgb=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv.cvtColor(small,cv.COLOR_BGR2RGB))
        result=face.detect_for_video(rgb,stamp)
        faces=result.face_landmarks
        detection=hands.detect_for_video(rgb,stamp)
        palms=detection.hand_landmarks
        w=self.win
        states=[classify([(p.x,p.y,p.z) for p in hand3d]) for hand3d in detection.hand_world_landmarks]
        im=np.zeros((H,W),np.uint8)
        if faces and result.facial_transformation_matrixes:
            self.face_cache=np.array([(p.x*W,p.y*H,-p.z*W) for p in faces[0]])
            self.rotation=result.facial_transformation_matrixes[0]
            self.seen=stamp
        stats=[]
        if self.face_cache is not None and stamp-self.seen<170:
            landmarks(view,self.face_cache[:,:2],self.win.boxes)
            stats=self.skull.draw(im,self.face_cache,self.rotation,stamp,self.win.boxes)
        candidates=[]
        hand_points=[coords(points) for points in palms]
        if w.boxes:
            self.arms.draw(im,pose,rgb,hand_points,stamp)
        fingers=np.zeros_like(im) if hand_points and w.boxes else None
        for p,state in zip(hand_points,states):
            if fingers is not None: hand(fingers,p)
            if state in ('fist','curl'): continue
            gap=length(p[4]-p[8])/max(1,length(p[5]-p[17]),length(p[0]-p[9]))
            candidates.append(((p[4]+p[8])/2,gap))
        if self.enabled and 'fist' in states:
            self.cancel_drag()
        elif self.enabled and w.owner!='mouse':
            if candidates:
                pos,gap=min(candidates,key=lambda z:length(z[0]-self.last) if self.last is not None else z[1])
                if self.last is not None and length(pos-self.last)>265:
                    w.end()
                    self.last=None
                    self.count=0
                self.missing=0
                if gap<(.85 if w.action else .41):
                    self.count+=1
                    self.last=pos if self.last is None else .65*pos+.35*self.last
                    if self.count==1: self.origin=pos
                    if self.count>=2:
                        w.start(self.origin,'hand')
                        w.drag(self.last)
                    cv.circle(view,pt(self.last),14,MINT,2,AA)
                else:
                    w.end()
                    self.count=0
                    self.last=None
            else:
                self.missing+=1
                if self.missing>3:
                    w.end()
                    self.last=None
                    self.count=0
        if fingers is not None:
            cv.max(im,fingers,dst=im)
        if stats and w.boxes:
            soften_face(view,w.boxes,self.face_cache)
        frame(view,w.boxes,im,stats)
        bar=view[652:702,70:1210]
        bar[:]=cv.addWeighted(bar,.18,np.full_like(bar,(29,21,23)),.82,0)
        label(view,'3D X-RAY  /  '+str(len(w.boxes)).zfill(2),92,684,MINT,.57)
        label(view,'Pinch or drag to scan' if self.enabled else 'Mouse only',240,683,WHITE,.47)
        label(view,'G  Gestures     R  Reset     U  Undo     C  Clear     F  Fullscreen     ESC  Exit',523,683,WHITE,.48)
        return view,len(faces),len(palms)

def main():
    source=sys.argv[1] if len(sys.argv)>1 else '0'
    live=source.isdecimal()
    cap=cv.VideoCapture(int(source) if live else source)
    if live:
        cap.set(cv.CAP_PROP_FRAME_WIDTH,W)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT,H)
    if not cap.isOpened():
        raise SystemExit('Cannot open camera or file. Check camera permissions or drag an MP4 onto Start.cmd.')
    name='LUMEN  /  3D X-Ray'
    app=Scanner()
    w=app.win
    full=False
    w.boxes=[(205,50,1075,615)]
    if not live:
        app.enabled=False
    try:
        with tracker('Face') as face, tracker('Hand') as hands, tracker('Pose') as pose:
            cv.namedWindow(name,cv.WINDOW_NORMAL)
            cv.resizeWindow(name,1024,576)
            cv.setMouseCallback(name,w.mouse)
            stamp=0
            while True:
                start=time.monotonic()
                ok,img=cap.read()
                if not ok:
                    if live: raise SystemExit('Camera stopped. Close other camera apps and retry.')
                    cap.set(cv.CAP_PROP_POS_FRAMES,0)
                    ok,img=cap.read()
                    if not ok: raise SystemExit('Video decoding failed.')
                stamp=max(stamp+1,int(start*1000))
                out,_,_=app.process(cv.flip(img,1) if live else img,face,hands,stamp,pose)
                cv.imshow(name,out)
                delay=1 if live else max(1,int(1000/(cap.get(cv.CAP_PROP_FPS) or 30)-(time.monotonic()-start)*1000))
                key=cv.waitKey(delay)&255
                if key in (27,113) or cv.getWindowProperty(name,cv.WND_PROP_VISIBLE)<1: break
                if key==ord('r'):
                    w.end()
                    w.boxes=[(205,50,1075,615)]
                if key==ord('c'):
                    w.end()
                    w.boxes.clear()
                if key==ord('u'):
                    w.end()
                    if w.boxes: w.boxes.pop()
                if key==ord('g'):
                    w.end()
                    app.enabled=not app.enabled
                    app.last=None
                    app.count=0
                if key==ord('f'):
                    full=not full
                    cv.setWindowProperty(name,cv.WND_PROP_FULLSCREEN,int(full))
    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__=='__main__':
    main()



