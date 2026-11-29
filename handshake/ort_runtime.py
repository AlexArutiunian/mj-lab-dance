"""Explicit ONNX execution provider; never silently claim CUDA on CPU fallback."""
from pathlib import Path
import onnxruntime as ort


def session(path,device='cpu',threads=1):
    opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
    providers=['CPUExecutionProvider']
    if device=='cuda':
        import nvidia
        # PyTorch cu130 packages its CUDA libraries under nvidia/cu13/lib;
        # ORT's automatic search still expects the older split package layout.
        for folder in nvidia.__path__:
            cuda=Path(folder)/'cu13/lib';cudnn=Path(folder)/'cudnn/lib'
            if cuda.is_dir():ort.preload_dlls(cuda=True,cudnn=False,directory=str(cuda))
            if cudnn.is_dir():ort.preload_dlls(cuda=False,cudnn=True,directory=str(cudnn))
        providers=[('CUDAExecutionProvider',{'device_id':0,'use_tf32':0}),'CPUExecutionProvider']
    elif device!='cpu':raise ValueError('Expected cpu or cuda')
    result=ort.InferenceSession(str(path),sess_options=opts,providers=providers)
    if device=='cuda' and 'CUDAExecutionProvider' not in result.get_providers():
        raise RuntimeError('Requested CUDA, but ONNX Runtime fell back to CPU')
    return result
