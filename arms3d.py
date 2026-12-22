"""OpenGL rendering of the upper arm, radius, ulna and eight wrist bones."""
from pathlib import Path
import moderngl as gl
import numpy as np
import cv2 as cv

VERTEX = """
#version 330
in vec3 position;
in vec3 normal;
uniform vec2 origin;
uniform vec2 viewport;
uniform mat3 bone;
uniform mat3 spin;
out vec3 n;
out float t;
void main(){
    vec3 p = bone * position;
    gl_Position = vec4(2.*(origin+p.xy)/viewport-1., -p.z/2048., 1.);
    n=spin*normal;
    t=position.y;
}
"""

FRAGMENT = """
#version 330
in vec3 n;
in float t;
uniform float partialArm;
out float light;
void main(){
    float f=abs(normalize(n).z);
    float rim=pow(1.-f,2.65);
    float ends=1.-smoothstep(.01,.23,min(t,1.-t));
    float opacity=mix(1.,smoothstep(.50,.82,t),partialArm);
    light=opacity*(.032+.53*rim+.025*ends+.042*(1.-f));
}
"""


def unit(v):
    return v / max(1.e-5, np.linalg.norm(v))


def length(v):
    return float(np.linalg.norm(v))


class Arms:
    def __init__(self, ctx, width, height):
        self.ctx=ctx
        self.program=ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        self.program['viewport'].value=(width,height)
        self.parts={}
        with np.load(Path(__file__).with_name('arm.npz')) as data:
            for part in ('upper','lower','carpal'):
                self.parts[part]=ctx.vertex_array(self.program,[
                    (ctx.buffer(data[part].tobytes()),'3f 3f','position','normal')
                ],ctx.buffer(data[part+'_idx'].tobytes()))
        self.fbo=ctx.simple_framebuffer((width,height),components=1)
        self.size=np.array([width,height])
        self.last_pose=-1000

        self.prev=None

    def segment(self, part, a, b, scale, sign, lean=0., partial=False):
        v=b-a
        span=length(v)
        if span<4 or scale<.08:
            return
        # Endpoints are locked to the 2-D joints. Tilt the cross-section
        # toward the camera according to depth reported by the pose model.
        axis=unit(np.array([v[0],v[1],span*np.clip(lean,-3.,3.)]))
        lateral=sign*unit(np.array([v[1],-v[0],0.]))
        forward=np.cross(lateral,axis)
        basis=np.column_stack([lateral,axis,forward])
        matrix=basis*np.array([scale,span/max(.1,length(axis[:2])),scale])
        prog=self.program
        prog['origin'].value=tuple(map(float,a))
        prog['bone'].write(matrix.T.astype('f').tobytes())
        prog['spin'].write(basis.T.astype('f').tobytes())
        prog['partialArm'].value=float(partial)
        self.parts[part].render()

    def track(self,tracker,rgb,stamp):
        if stamp-self.last_pose>=55:
            result=tracker.detect_for_video(rgb,stamp)
            self.last_pose=stamp
            if result.pose_landmarks:
                marks=result.pose_landmarks[0]
                path=np.array([[m.x,m.y] for m in marks])*self.size
                conf=np.array([m.visibility for m in marks])
                world=np.array([[m.x,m.y,-m.z] for m in result.pose_world_landmarks[0]])
                if self.prev is not None and stamp-self.prev[0]<190:
                    old=self.prev[1]
                    motion=np.linalg.norm(path-old,axis=1)
                    alpha=np.clip(.52+motion/140.,.52,1.)[:,None]
                    path=alpha*path+(1-alpha)*old
                self.prev=(stamp,path,conf,world)
        if self.prev is None or stamp-self.prev[0]>180:
            return None
        return self.prev[1:]

    def draw(self,im,tracker,rgb,hands,stamp):
        pose=self.track(tracker,rgb,stamp)
        if not hands and pose is None:
            return
        self.fbo.use()
        self.fbo.clear()
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func=gl.ONE,gl.ONE
        # Build each palm's wrist, direction and pixel scale.
        palms=[]
        for p in hands:
            wrist=p[0]
            v=p[9]-wrist
            size=max(length(p[5]-p[17])/72.,length(v)/94.)
            if size<.1: continue
            axis=unit(v)
            side=np.array([axis[1],-axis[0]])
            sign=1 if (p[5]-p[17])@side>0 else -1
            self.segment('carpal',wrist,wrist+v*.29,size,sign)
            palms.append((wrist,axis,size,sign))
        remaining=set(range(len(palms)))
        if pose is not None:
            xy,conf,xyz=pose
            torso=length(xy[11]-xy[12])
            matches={}
            pairs=sorted((length(p[0]-xy[15+i]),i,k)
                         for i in range(2) for k,p in enumerate(palms))
            for dist,i,k in pairs:
                if k in remaining and i not in matches and dist<max(95,torso*.42,110*palms[k][2]):
                    matches[i]=k
                    remaining.remove(k)
            for i in range(2):
                s,e,w=11+i,13+i,15+i
                shoulder,elbow,wrist=xy[[s,e,w]]
                side=1 if i==0 else -1
                def lean(a,b):
                    d=xyz[b]-xyz[a]
                    return float(d[2]/max(.04,length(d[:2])))
                upper=length(shoulder-elbow)
                size=np.clip(max(torso/375,upper/300),.20,3.5)
                if conf[s]>.45 and conf[e]>.32 and upper>20:
                    self.segment('upper',shoulder,elbow,size,side,lean(s,e))
                if i in matches:
                    k=matches[i]
                    wrist,axis,hand_scale,side=palms[k]
                    if conf[e]<.29:
                        remaining.add(k)
                        continue
                    size=.40*size+.60*hand_scale
                elif min(conf[w],conf[e])<.41:
                    continue
                self.segment('lower',elbow,wrist,size,side,lean(e,w))
        # A close-up hand often puts the elbow outside the camera. Show only
        # the distal forearm with a soft fade instead of inventing a joint.
        for k in remaining:
            wrist,axis,size,side=palms[k]
            self.segment('lower',wrist-axis*size*238,wrist,size,side,partial=True)
        raw=self.fbo.read(components=1,alignment=1)
        arms=np.frombuffer(raw,np.uint8).reshape(im.shape)
        cv.max(im,arms,dst=im)

