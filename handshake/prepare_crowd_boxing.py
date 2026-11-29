"""Export the existing local boxing PPO actor to ONNX; no training or downloads.

Run in dance_sim/.venv, where the training MJLab config and Torch are installed.
The checkpoint and motion remain in the local cache, never in Git.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json
import numpy as np

def main():
    import torch,onnx,onnxruntime as ort
    from onnx import helper as h,numpy_helper as nh,TensorProto
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path.home()/'Videos/box1_policy_model5000/model_5000.pt')
    p.add_argument('--motion',type=Path,default=Path.home()/'Videos/box1_policy_model5000/box1_from_82s_g1_50fps.npz')
    p.add_argument('--source',type=Path,default=Path('/home/al/Github/mj-lab-dance/dance_sim/scripts/box1_two_robot_contact.py'))
    p.add_argument('--out',type=Path,default=Path.home()/'.cache/g1-world/crowd');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('existing_boxing',a.source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    import shutil
    if a.motion.resolve()!=(a.out/'boxing.npz').resolve():shutil.copy2(a.motion,a.out/'boxing.npz')
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)['actor_state_dict']
    initial=[];nodes=[]
    def init(name,v):initial.append(nh.from_array(np.asarray(v,np.float32),name))
    init('mean',state['obs_normalizer._mean'].numpy().reshape(-1));init('std',state['obs_normalizer._std'].numpy().reshape(-1)+1e-8)
    nodes=[h.make_node('Sub',['obs','mean'],['centered']),h.make_node('Div',['centered','std'],['normalized'])];last='normalized'
    for n,i in enumerate((0,2,4,6)):
        init('w'+str(n),state[f'mlp.{i}.weight'].numpy().T);init('b'+str(n),state[f'mlp.{i}.bias'].numpy())
        nodes+=[h.make_node('MatMul',[last,'w'+str(n)],['linear'+str(n)]),h.make_node('Add',['linear'+str(n),'b'+str(n)],['affine'+str(n)])]
        last='affine'+str(n)
        if n<3:nodes.append(h.make_node('Elu',[last],['hidden'+str(n)]));last='hidden'+str(n)
    nodes.append(h.make_node('Identity',[last],['action']))
    graph=h.make_graph(nodes,'local_boxing_ppo',[h.make_tensor_value_info('obs',TensorProto.FLOAT,['batch',154])],[h.make_tensor_value_info('action',TensorProto.FLOAT,['batch',29])],initial)
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',17)]);model.ir_version=9;onnx.checker.check_model(model);onnx.save(model,a.out/'boxing.onnx')
    actor=mod.Actor(a.checkpoint);session=ort.InferenceSession(str(a.out/'boxing.onnx'),providers=['CPUExecutionProvider'])
    errors=[]
    for obs in np.random.default_rng(11).normal(0,.5,(32,154)).astype(np.float32):
        errors.append(float(np.max(np.abs(actor(obs)-session.run(None,{'obs':obs[None]})[0][0]))))
    if max(errors)>1e-4:raise RuntimeError('ONNX mismatch '+str(max(errors)))
    kp,kd,effort=mod.resolved_pd()
    metadata=dict(joints=mod.JOINTS,default=mod.defaults().tolist(),scale=mod.resolved_scales().tolist(),kp=kp.tolist(),kd=kd.tolist(),effort=effort.tolist(),
                  robot_xml=str(mod.ROBOT_XML),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),max_onnx_error=max(errors),seed=11)
    (a.out/'boxing.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata),flush=True)
if __name__=='__main__':main()
