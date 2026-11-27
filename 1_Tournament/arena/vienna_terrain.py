"""Authored 3D route profile, with the same mitered triangles as Three.js."""
import json
from pathlib import Path
import numpy as np

TRACK=json.loads((Path(__file__).parent/'tracks/vienna.json').read_text())
POINTS=np.asarray(TRACK['waypoints_m'])
HEIGHTS=np.asarray(TRACK['elevations_m'])
BASE=TRACK['base_height_m']
VECTORS=np.roll(POINTS,-1,axis=0)-POINTS
LENGTHS=np.linalg.norm(VECTORS,axis=1)
UNITS=VECTORS/LENGTHS[:,None]
LENGTHS_3D=np.hypot(LENGTHS,np.roll(HEIGHTS,-1)-HEIGHTS)
MITERS=[]
for i in range(len(POINTS)):
    a,b=UNITS[i-1],UNITS[i]
    n=np.array([-a[1]-b[1],a[0]+b[0]]);n/=np.linalg.norm(n)
    MITERS.append(n/np.dot(n,[-b[1],b[0]]))
MITERS=np.array(MITERS)
SEG3_STATIONS=[(0.34,0.0),(0.375,-0.018),(0.405,-0.018),(0.44,0.0),(0.56,0.0),(0.595,-0.018),(0.625,-0.018),(0.66,0.0)]
def _seg3_slice(t,dz=0.0):
    a,b=POINTS[3],POINTS[4]
    u=UNITS[3];perp=np.array([-u[1],u[0]]);hw=TRACK['width_m']/2;h=BASE+HEIGHTS[3]+t*(HEIGHTS[4]-HEIGHTS[3])+dz
    return np.array([np.r_[a+t*(b-a)+perp*side*hw,h] for side in [-1,1]])
CROSS=np.array([[np.r_[p+MITERS[i]*side*TRACK['width_m']/2,BASE+HEIGHTS[i]] for side in [-1,1]] for i,p in enumerate(POINTS)])
TRIANGLES=[]
for i in range(len(POINTS)):
    j=(i+1)%len(POINTS)
    if i==3:
        strips=[CROSS[3],*[_seg3_slice(t,dz) for t,dz in SEG3_STATIONS],CROSS[4]]
        for s in range(len(strips)-1):
            TRIANGLES.extend([[strips[s][0],strips[s+1][0],strips[s][1]],[strips[s+1][0],strips[s+1][1],strips[s][1]]])
    else:
        TRIANGLES.extend([[CROSS[i,0],CROSS[j,0],CROSS[i,1]],[CROSS[j,0],CROSS[j,1],CROSS[i,1]]])
TRIANGLES=np.asarray(TRIANGLES)


def height_at(x,y,scale=1.):
    for a,b,c in TRIANGLES:
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den
        v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den
        if u>=-1e-7 and v>=-1e-7 and u+v<=1+1e-7:
            h=u*a[2]+v*b[2]+(1-u-v)*c[2]
            return float(BASE+scale*(h-BASE))
    return 0.


def grade_at(segment,scale=1.):
    i=segment%len(POINTS)
    return float(np.arctan2(scale*(HEIGHTS[(i+1)%len(POINTS)]-HEIGHTS[i]),LENGTHS[i]))
