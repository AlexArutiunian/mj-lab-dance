"""Display-only orthographic projections; source landmarks stay unchanged."""
import cv2
import numpy as np


def project(points, axes, width=480, height=800):
    xy=np.asarray(points)[:,axes]
    finite=np.isfinite(xy).all(axis=1)
    if not finite.any():return np.full_like(xy,np.nan)
    low=xy[finite].min(0);high=xy[finite].max(0)
    extent=np.maximum(high-low,.1)
    scale=min((width-80)/extent[0],(height-150)/extent[1])
    return (xy-(low+high)/2)*scale+np.array([width/2,(75+height-35)/2])


def draw_skeleton(points,edges):
    canvas=np.full((800,1440,3),24,np.uint8)
    for column,(axes,title) in enumerate([((0,1),'Front'),((2,1),'Side'),((0,2),'Top')]):
        pixels=project(points,axes)
        cv2.putText(canvas,title,(column*480+20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(240,240,240),2)
        cv2.line(canvas,(column*480,60),(column*480,799),(55,55,55),1)
        for a,b in edges:
            if not np.isfinite(pixels[[a,b]]).all():continue
            pa=tuple(np.rint(pixels[a]+[column*480,0]).astype(int))
            pb=tuple(np.rint(pixels[b]+[column*480,0]).astype(int))
            cv2.line(canvas,pa,pb,(70,240,120),2,cv2.LINE_AA)
        # Anatomical neck marker: show the estimate rather than silently moving it.
        if len(points)>69 and np.isfinite(pixels[69]).all():
            neck=tuple(np.rint(pixels[69]+[column*480,0]).astype(int))
            cv2.circle(canvas,neck,5,(0,200,255),-1,cv2.LINE_AA)
            cv2.putText(canvas,'neck',(neck[0]+8,neck[1]),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,200,255),1)
    return canvas
