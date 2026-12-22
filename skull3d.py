"""Depth-aware X-ray rendering of a segmented BodyParts3D skull and mandible."""
from pathlib import Path
import numpy as np
import cv2 as cv
import moderngl as gl

VERTEX = """
#version 330
in vec3 position;
in vec3 normal;
in float moving;
in float tooth;
uniform mat3 pose;
uniform float jaw;
uniform float lowerScale;
out vec3 n;
out float dental;
out float depthmm;
out float facial;
out float enamel;
out float crownDepth;
void main(){
    vec3 p = position;
    vec3 norm = normal;
    // Fit the vault inside the hairline and broaden the lower face.
    float brow=smoothstep(-60.,-16.,p.y);
    float cheek=smoothstep(-20.,24.,p.y);
    float front=smoothstep(-95.,-6.,p.z);
    float width=1.02+.054*cheek+.08*tooth;
    p.x*=width;
    norm.x/=width;
    if(p.y<0.){
        p.y*=.88;
        norm.y/=.88;
    }
    // Adjust the tooth row with the maxilla and mandible, keeping occlusion.
    if(tooth>.5){
        p.y=61.+1.12*(p.y-61.);
        p.z+=1.6;
    }
    if(p.y>0.){
        p.y*=lowerScale;
        norm.y/=lowerScale;
    }
    // Both lower teeth and mandible rotate about the two condyles.
    if(moving>0.5){
        vec3 joint = vec3(0.,14.*lowerScale,-73.);
        float c=cos(jaw), s=sin(jaw);
        mat2 hinge=mat2(c,-s,s,c);
        p.yz=hinge*(p.yz-joint.yz)+joint.yz;
        p.z+=jaw*12.;
        norm.yz=hinge*norm.yz;
    }
    p=pose*p;
    n=pose*norm;
    // Bright enamel at the biting edges, dimmer roots behind bone.
    crownDepth=abs(position.y-61.);
    enamel=tooth;
    dental=tooth*(1.-smoothstep(7.5,12.5,crownDepth));
    facial=brow*front;
    depthmm=p.z;
    // Origin is the midpoint of the eyes. Readback uses image-space Y.
    gl_Position=vec4(p.xy/210.,-p.z/240.,1.);
}
"""

FRAGMENT = """
#version 330
in vec3 n;
in float dental;
in float depthmm;
in float facial;
in float enamel;
in float crownDepth;
uniform int layer;
uniform sampler2D nearest;
out float light;
void main(){
    vec3 normal=normalize(n);
    float facing=abs(normal.z);
    float rim=pow(1.-facing,3.8);
    float toothEdge=pow(1.-facing,1.5);
    float neck=1.-smoothstep(.2,1.8,abs(crownDepth-(8.6-2.2*toothEdge)));
    float bite=1.-smoothstep(.55,1.85,crownDepth);
    float toothLight=.02+.22*toothEdge+dental*(.10+.48*toothEdge+.12*bite)+neck*.18;
    float side=pow(1.-facing,1.6);
    float soft=abs(dot(normal,normalize(vec3(-.5,-.8,.65))));
    if(layer==0){
        // Preserve the sockets while rounding the temple, jaw and cheek.
        float bone=.023+.036*soft+.055*side+.43*rim;
        light=mix(bone*(1.+facial*.16),toothLight,enamel);
    }else{
        ivec2 p=ivec2(gl_FragCoord.xy);
        float z=texelFetch(nearest,p,0).r;
        float dist=(.5-z)*480.-depthmm;
        if(dist<.2){
            // Trace discontinuities in the nearest surface, not triangle edges.
            vec4 taps=vec4(texelFetchOffset(nearest,p,0,ivec2(1,0)).r,
                           texelFetchOffset(nearest,p,0,ivec2(-1,0)).r,
                           texelFetchOffset(nearest,p,0,ivec2(0,1)).r,
                           texelFetchOffset(nearest,p,0,ivec2(0,-1)).r);
            float dz=(max(max(taps.x,taps.y),max(taps.z,taps.w))-z)*480.;
            light=(.44+.10*facial)*smoothstep(2.2,10.,dz);
        }else{
            float weight=(.29+.115*facial)*exp(-dist/33.);
            light=mix(.009+.80*rim,.34*toothLight+.085*toothEdge,enamel)*weight;
        }
    }
}
"""

class Skull:
    def __init__(self):
        ctx=self.ctx=gl.create_standalone_context(require=330)
        self.program=ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        with np.load(Path(__file__).with_name('skull.npz')) as model:
            self.vao=ctx.vertex_array(self.program,[
                (ctx.buffer(model['v'].tobytes()),'3f 3f 1f 1f','position','normal','moving','tooth')
            ],ctx.buffer(model['f'].tobytes()))
        self.size=768
        dims=(self.size,self.size)
        self.color=ctx.texture(dims,1)
        self.depth=ctx.depth_texture(dims)
        self.depth.compare_func=''
        self.solid=ctx.framebuffer([self.color],self.depth)
        self.layers=ctx.framebuffer([self.color])
        self.dummy=ctx.texture((1,1),1)
        self.program['nearest'].value=0
        self.previous=None
        # Roll off highlights in the sinuses and overlapping molars.
        x=np.arange(256,dtype=np.float32)
        self.curve=np.uint8(np.minimum(1.32*x,96.+85.*np.tanh((x-73.)/86.)))

    def render(self,pose,jaw,lower_scale=1.):
        ctx=self.ctx
        self.program['pose'].write(np.asarray(pose.T,dtype='f').tobytes())
        self.program['jaw'].value=float(jaw)
        self.program['lowerScale'].value=float(lower_scale)
        self.solid.use()
        self.dummy.use(0)
        self.solid.clear(depth=1.0)
        ctx.enable_only(gl.DEPTH_TEST)
        self.program['layer'].value=0
        self.vao.render()
        self.layers.use()
        self.depth.use(0)
        ctx.enable_only(gl.BLEND)
        ctx.blend_func=gl.ONE,gl.ONE
        self.program['layer'].value=1
        self.vao.render()
        raw=self.layers.read(components=1,alignment=1)
        return np.frombuffer(raw,np.uint8).reshape(self.size,self.size)

    def draw(self,im,landmarks,rotation,stamp,boxes):
        flip=np.diag([1.,-1.,1.])
        rot=flip@rotation[:3,:3]@flip
        eye=(landmarks[33]+landmarks[263])/2
        scale=np.linalg.norm(landmarks[33]-landmarks[263])/91.
        gap=np.linalg.norm(landmarks[13]-landmarks[14])/max(.1,scale)
        jaw=np.clip((gap-1.5)/78.,0.,.54)
        height=(landmarks[152]-eye) @ rot[:,1]/max(.1,scale)
        lower_scale=np.clip((height-72*np.sin(jaw)-4)/92.,.98,1.23)
        if self.previous is not None:
            t,r,a,s,j,l=self.previous
            if 0<stamp-t<150 and np.linalg.norm(a-eye)<scale*40:
                alpha=1.-np.exp(-(stamp-t)/32.)
                rot=r+(rot-r)*alpha
                eye=a+(eye-a)*alpha
                scale=s+(scale-s)*alpha
                jaw=j+(jaw-j)*alpha
                lower_scale=l+(lower_scale-l)*alpha*.25
        u,_,vt=np.linalg.svd(rot)
        rot=u@vt
        self.previous=(stamp,rot,eye,scale,jaw,lower_scale)
        pitch,yaw,roll=cv.RQDecomp3x3(rot)[0]
        x,y=eye[:2]
        if any(a<x+205*scale and c>x-205*scale and b<y+205*scale and d>y-205*scale for a,b,c,d in boxes):
            pixels=self.render(rot,jaw,lower_scale)
            factor=420.*scale/self.size
            if factor<.88:
                pixels=cv.GaussianBlur(pixels,(3,3),.62)
            # Project directly into the clipped viewport, even at close range.
            ox,oy=x-210*scale,y-210*scale
            x0,y0=max(0,int(ox)),max(0,int(oy))
            x1,y1=min(im.shape[1],int(x+210*scale)),min(im.shape[0],int(y+210*scale))
            if x1>x0 and y1>y0:
                affine=np.array([[factor,0.,ox-x0],[0.,factor,oy-y0]])
                target=im[y0:y1,x0:x1]
                cv.warpAffine(pixels,affine,(x1-x0,y1-y0),dst=target)
                # Restore very thin cortical margins after resampling.
                blurred=cv.GaussianBlur(target,(5,5),1.0)
                cv.addWeighted(target,1.27,blurred,-.24,0,dst=target)
                cv.LUT(target,self.curve,dst=target)
        return [f'YAW   {yaw:+.0f} deg',f'PITCH {pitch:+.0f} deg',f'ROLL  {roll:+.0f} deg',f'JAW   {jaw/.54:.0%}']

