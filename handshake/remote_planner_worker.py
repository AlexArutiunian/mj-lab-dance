"""Stateless SONIC planner over SSH stdio; no listener or physical state."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import onnxruntime as ort


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path.home()/'.cache/g1-policies/sonic-low-latency/planner_sonic.onnx')
    args=p.parse_args();ort.preload_dlls()
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1;opts.log_severity_level=3
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    opts.add_session_config_entry('session.inter_op.allow_spinning','0')
    session=ort.InferenceSession(str(args.weights),sess_options=opts,providers=[('CUDAExecutionProvider',{'device_id':0,'use_tf32':0}),'CPUExecutionProvider'])
    if 'CUDAExecutionProvider' not in session.get_providers():raise RuntimeError('Remote CUDA provider unavailable')
    # First CUDA execution allocates kernels; warm it before declaring ready.
    context=np.zeros((1,4,36),np.float32);context[:,:,2]=.78;context[:,:,3]=1
    warm=dict(context_mujoco_qpos=context,target_vel=np.array([.01],np.float32),mode=np.array([0],np.int64),
        movement_direction=np.zeros((1,3),np.float32),facing_direction=np.array([[1,0,0]],np.float32),
        random_seed=np.array([1234],np.int64),has_specific_target=np.zeros((1,1),np.int64),
        specific_target_positions=np.zeros((1,4,3),np.float32),specific_target_headings=np.zeros((1,4),np.float32),
        allowed_pred_num_tokens=np.array([[1]*6+[0]*5],np.int64),height=np.array([-1],np.float32))
    session.run(None,warm)
    with args.weights.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    print(json.dumps(dict(protocol=1,ready=True,sha256=digest)),flush=True)
    for raw in sys.stdin:
        try:
            request=json.loads(raw)
            feed={i.name:np.asarray(request[i.name],dtype=np.float32 if i.type=='tensor(float)' else np.int64) for i in session.get_inputs()}
            begin=time.perf_counter();poses,count=session.run(None,feed)
            print(json.dumps(dict(poses=poses.tolist(),count=count.tolist(),inference_ms=(time.perf_counter()-begin)*1000),allow_nan=False),flush=True)
        except Exception as error:print(json.dumps(dict(error=str(error))),flush=True)


if __name__=='__main__':main()
