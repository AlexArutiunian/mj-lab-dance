// Pure observation / actor helpers. Same normalizer and ELU MLP as boxing_policy.py.
import {mul,inv} from './model.js';
const isVector=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
export function validate(b){
  if(b?.format!=='g1-boxing-v1'||!isVector(b.mean,154)||!isVector(b.std,154)||b.std.some(x=>x<0))throw Error('Неверный формат или normalizer 154');
  if(!Array.isArray(b.layers)||b.layers.length!==4)throw Error('Требуется исходная MLP из 4 слоёв');
  let n=154;
  for(const l of b.layers){if(!Number.isInteger(l.out)||l.out<1||l.out>4096||!isVector(l.w,l.out*n)||!isVector(l.b,l.out))throw Error('Неверные веса MLP');n=l.out;}
  if(n!==29||!Array.isArray(b.names)||b.names.length!==29||new Set(b.names).size!==29)throw Error('Неверный action/joint contract');
  for(const key of ['default','scale','kp','kd'])if(!isVector(b[key],29))throw Error('Неверный '+key);
  if(![25,50].includes(b.fps)||!Array.isArray(b.frames)||b.frames.length<2||b.frames.length>100000)throw Error('Неверная частота или motion');
  for(const f of b.frames)if(!isVector(f.q,29)||!isVector(f.dq,29)||!isVector(f.root,3)||!isVector(f.quat,4)||!isVector(f.anchor,4))throw Error('Неверный кадр motion');
  return b;
}
export function actor(b,obs){
  let x=Float32Array.from(obs,(v,i)=>(v-b.mean[i])/(b.std[i]+1e-8));
  for(let k=0;k<b.layers.length;k++){
    const l=b.layers[k],y=new Float32Array(l.out);
    for(let i=0;i<y.length;i++){
      let v=l.b[i];for(let j=0;j<x.length;j++)v+=l.w[i*x.length+j]*x[j];
      y[i]=k===b.layers.length-1||v>=0?v:Math.expm1(v);
    }x=y;
  }
  if(!x.every(Number.isFinite))throw Error('Нечисловое действие');
  return x;
}
export function relative6(real,goal){
  const [w,x,y,z]=mul(inv(real),goal);
  return [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(x*z-y*w),2*(y*z+x*w)];
}
export function observation(frame,anchor,actual,gyro,q,dq,previous,defaults){
  const o=new Float32Array(154);o.set(frame.q,0);o.set(frame.dq,29);o.set(relative6(actual,anchor),58);o.set(gyro,64);
  for(let j=0;j<29;j++){o[67+j]=q[j]-defaults[j];o[96+j]=dq[j];}o.set(previous,125);return o;
}
