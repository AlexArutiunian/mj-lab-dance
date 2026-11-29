"""FAB-L adapter for the existing D415/Quest capture and recording interface."""
from types import SimpleNamespace
import numpy as np


class FABAdapter:
    def __init__(self,fast=True):
        from fab.predictor import FABPredictor
        self.model=FABPredictor('fab-l',fast=fast,smpl_fitter='',parts=False,mask=False,
                                bm_dir='/home/al/.cache/fab/no_smpl_fit')
        self.provider='FAB CUDA / '+str(self.model.backend)
        self.K=None

    def set_intrinsics(self,fx,fy,cx,cy):
        self.K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],np.float32)

    def predict(self,rgb,boxes=None,timestamp=None):
        import torch
        # The default full-image ROI uses actual person detection. An explicitly
        # selected smaller ROI remains a user-controlled crop, as before.
        manual=None
        if boxes is not None:
            box=np.asarray(boxes).reshape(-1,4)
            full=np.array([0,0,rgb.shape[1],rgb.shape[0]])
            if not np.allclose(box[0],full):manual=box
        people=self.model.predict(rgb,K=self.K,boxes=manual)
        torch.cuda.synchronize()
        result=[]
        if people:
            people=[max(people,key=lambda p:float(np.prod(np.asarray(p['box'])[2:]-np.asarray(p['box'])[:2])))]
        for p in people:
            points=np.asarray(p['keypoints3d'],dtype=np.float32)
            if points.shape!=(70,3) or not np.isfinite(points).all():continue
            root=(points[9]+points[10])*.5
            result.append(SimpleNamespace(joints_3d_cam=points,joints_3d_local=points-root,
                joints_2d=np.asarray(p['keypoints2d_projected'],dtype=np.float32),
                mhr_params=np.full(204,np.nan,np.float32),bbox=np.asarray(p['box']),
                g1_q=p.get('g1_q'),g1_root=p.get('g1_root')))
        return result
