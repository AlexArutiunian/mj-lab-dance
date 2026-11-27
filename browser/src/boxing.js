import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import loadMujoco from '@mujoco/mujoco';
import wasmUrl from '@mujoco/mujoco/mujoco.wasm?url';
import {validate,actor,observation} from './boxing-core.js';
import {mul} from './model.js';
import './boxing.css';
const $=id=>document.getElementById(id);
const status=s=>$('status').textContent=s;
const scene=new THREE.Scene();scene.background=new THREE.Color(0x172536);
const camera=new THREE.PerspectiveCamera(42,1,.02,100);camera.up.set(0,0,1);camera.position.set(1.7,-3.6,2.1);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(2,devicePixelRatio));$('view').append(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);controls.target.set(0,0,.75);controls.enableDamping=true;
scene.add(new THREE.HemisphereLight(0xe4efff,0x40516a,2.5));const light=new THREE.DirectionalLight(0xffffff,3);light.position.set(2,-4,5);scene.add(light);
const ring=new THREE.Mesh(new THREE.PlaneGeometry(6,6),new THREE.MeshStandardMaterial({color:0x263e52}));ring.position.z=-.004;scene.add(ring);
const grid=new THREE.GridHelper(6,12,0x62798f,0x40566a);grid.rotation.x=Math.PI/2;scene.add(grid);
new ResizeObserver(()=>{const v=$('view');renderer.setSize(v.clientWidth,v.clientHeight,false);camera.aspect=v.clientWidth/v.clientHeight;camera.updateProjectionMatrix();}).observe($('view'));
let mj,model,data,parts=[],players=[],bundle=null,running=false,frame=0,elapsed=0,acc=0,last=performance.now(),ready=false;
const keys=new Set(),allowed=new Set(['KeyW','KeyS','KeyA','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight']);
function twoRobotXML(xml){
  const doc=new DOMParser().parseFromString(xml,'application/xml');
  if(doc.querySelector('parsererror'))throw Error('Некорректный MJCF');
  const root=doc.documentElement,world=root.querySelector('worldbody'),act=root.querySelector('actuator'),sens=root.querySelector('sensor');
  const sections=[world,act,sens,root.querySelector('contact')].filter(Boolean);
  for(const section of sections){
    const original=[...section.children];section.replaceChildren();
    for(const prefix of ['a_','b_'])for(const child of original){
      const clone=child.cloneNode(true);
      for(const node of [clone,...clone.querySelectorAll('*')]){
        for(const attr of ['name','joint','joint1','joint2','site','site1','site2','body','body1','body2','geom','geom1','geom2','objname','refname']){
          if(node.hasAttribute(attr))node.setAttribute(attr,prefix+node.getAttribute(attr));
        }
      }section.append(clone);
    }
  }
  root.querySelector('keyframe')?.remove();
  let option=root.querySelector('option');if(!option){option=doc.createElement('option');root.insertBefore(option,root.firstChild);}
  option.setAttribute('timestep','0.002');option.setAttribute('gravity','0 0 -9.81');
  const floor=doc.createElement('geom');floor.setAttribute('type','plane');floor.setAttribute('name','ground');floor.setAttribute('size','20 20 .1');world.append(floor);
  return new XMLSerializer().serializeToString(doc);
}
function id(type,name){const i=mj.mj_name2id(model,mj.mjtObj[type].value,name);if(i<0)throw Error('Missing '+name);return i;}
function makePlayer(prefix,index,names){
  const root=id('mjOBJ_JOINT',prefix+'floating_base_joint'),torso=id('mjOBJ_BODY',prefix+'torso_link'),gyro=id('mjOBJ_SENSOR',prefix+'imu_gyro');
  const joints=names.map(name=>{const j=id('mjOBJ_JOINT',prefix+name);return {j,q:model.jnt_qposadr[j],v:model.jnt_dofadr[j]};});
  const motors=joints.map(({j,q,v})=>{let i=0;while(i<model.nu&&model.actuator_trnid[i*2]!==j)i++;if(i===model.nu)throw Error('Missing actuator');return {i,q,v,lo:model.actuator_ctrlrange[i*2],hi:model.actuator_ctrlrange[i*2+1]};});
  return {index,rootQ:model.jnt_qposadr[root],rootV:model.jnt_dofadr[root],torso,gyro:model.sensor_adr[gyro],motors,previous:new Float32Array(29)};
}
function reset(){
  running=false;keys.clear();frame=0;elapsed=0;acc=0;
  mj.mj_resetData(model,data);
  for(const p of players){
    const f=bundle?.frames[0],rot=p.index?[0,0,0,1]:[1,0,0,0];
    data.qpos.set([p.index?.425:-.425,0,f?.root[2]??.8,...(f?mul(rot,f.quat):rot)],p.rootQ);
    p.previous.fill(0);
    if(f)for(let j=0;j<29;j++){const m=p.motors[j];data.qpos[m.q]=f.q[j];data.qvel[m.v]=f.dq[j];}
  }
  mj.mj_forward(model,data);updateMeshes();$('clock').textContent='0.00 с';$('start').textContent='Старт';status(bundle?'Политика готова':'Нужен экспорт boxing-policy');
}
function install(raw){
  const b=validate(raw);const next=['a_','b_'].map((p,i)=>makePlayer(p,i,b.names));bundle=b;players=next;reset();$('start').disabled=false;
}
function updateMeshes(){
  for(const {id:i,mesh} of parts){const x=data.geom_xpos.subarray(i*3,i*3+3),r=data.geom_xmat.subarray(i*9,i*9+9);mesh.matrix.set(r[0],r[1],r[2],x[0],r[3],r[4],r[5],x[1],r[6],r[7],r[8],x[2],0,0,0,1);mesh.matrixWorldNeedsUpdate=true;}
}
async function init(){
  mj=await loadMujoco({locateFile:n=>n.endsWith('.wasm')?wasmUrl:n});mj.FS.mkdir('/g1');mj.FS.mkdir('/g1/meshes');
  const base=new URL('./model/',document.baseURI);const manifest=await (await fetch(new URL('manifest.json',base))).json();
  if(manifest.model!=='g1_29dof')throw Error('Ожидается G1 29 DOF');
  await Promise.all(manifest.files.map(async name=>{const res=await fetch(new URL(name,base));if(!res.ok)throw Error('Missing '+name);mj.FS.writeFile('/g1/'+name,new Uint8Array(await res.arrayBuffer()));}));
  const xml=twoRobotXML(new TextDecoder().decode(mj.FS.readFile('/g1/g1.xml')));mj.FS.writeFile('/g1/boxing.xml',new TextEncoder().encode(xml));
  model=mj.MjModel.from_xml_path('/g1/boxing.xml');data=new mj.MjData(model);
  if(model.nq!==72||model.nv!==70||model.nu!==58)throw Error('Ожидается общая сцена 2 × G1');
  for(let i=0;i<model.ngeom;i++){
    if(model.geom_group[i]!==1||model.geom_type[i]!==7)continue;
    const k=model.geom_dataid[i],v=model.mesh_vertadr[k],n=model.mesh_vertnum[k],f=model.mesh_faceadr[k],fn=model.mesh_facenum[k];
    const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(Float32Array.from(model.mesh_vert.subarray(v*3,(v+n)*3)),3));g.setIndex(new THREE.BufferAttribute(Uint32Array.from(model.mesh_face.subarray(f*3,(f+fn)*3)),1));g.computeVertexNormals();
    const owner=mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY.value,model.geom_bodyid[i]);const rgba=model.geom_rgba.subarray(i*4,i*4+4);
    const color=new THREE.Color().setRGB(rgba[0],rgba[1],rgba[2]).lerp(new THREE.Color(owner?.startsWith('a_')?0x377bc9:0xcf5349),.28);
    const mesh=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color,metalness:.25,roughness:.5,side:THREE.DoubleSide}));mesh.matrixAutoUpdate=false;scene.add(mesh);parts.push({id:i,mesh});
  }
  players=['a_','b_'].map((p,i)=>({index:i,rootQ:model.jnt_qposadr[id('mjOBJ_JOINT',p+'floating_base_joint')],previous:new Float32Array(29),motors:[]}));
  ready=true;$('reset').disabled=false;reset();
  // Optional published export; do not pretend another policy is the boxing checkpoint.
  try{const res=await fetch(new URL('./boxing/policy.json',document.baseURI));if(res.ok&&res.headers.get('content-type')?.includes('json'))install(await res.json());}catch(e){status('Загрузите локальный экспорт: '+e.message);}
}
function step(){
  const f=bundle.frames[frame],targets=[];
  for(const p of players){
    const q=p.motors.map(m=>data.qpos[m.q]),dq=p.motors.map(m=>data.qvel[m.v]),actual=Array.from(data.xquat.subarray(p.torso*4,p.torso*4+4)),anchor=p.index?mul([0,0,0,1],f.anchor):f.anchor;
    const a=actor(bundle,observation(f,anchor,actual,data.sensordata.subarray(p.gyro,p.gyro+3),q,dq,p.previous,bundle.default));p.previous.set(a);targets.push(a.map((x,j)=>bundle.default[j]+bundle.scale[j]*x));
  }
  const axes=[['KeyW','KeyS','KeyA','KeyD'],['ArrowUp','ArrowDown','ArrowLeft','ArrowRight']];
  for(let sub=0;sub<Math.round(1/bundle.fps/.002);sub++){
    data.xfrc_applied.fill(0);
    for(const p of players){
      const [up,down,left,right]=axes[p.index],forward=+keys.has(up)-+keys.has(down),turn=+keys.has(left)-+keys.has(right);
      const quat=data.qpos.subarray(p.rootQ+3,p.rootQ+7),[w,x,y,z]=quat,o=p.torso*6;
      data.xfrc_applied[o]=15*forward*(1-2*(y*y+z*z));data.xfrc_applied[o+1]=15*forward*2*(x*y+w*z);data.xfrc_applied[o+5]=8*turn;
      p.motors.forEach((m,j)=>{const u=bundle.kp[j]*(targets[p.index][j]-data.qpos[m.q])-bundle.kd[j]*data.qvel[m.v];data.ctrl[m.i]=Math.max(m.lo,Math.min(m.hi,u));});
    }
    const a=players[0],b=players[1],dx=data.qpos[b.rootQ]-data.qpos[a.rootQ],dy=data.qpos[b.rootQ+1]-data.qpos[a.rootQ+1],d=Math.hypot(dx,dy),t=Math.min(10,Math.max(0,(d-.9)*20));
    if(d>1e-6)for(const p of players){const sign=p.index?-1:1;data.xfrc_applied[p.torso*6]+=sign*t*dx/d;data.xfrc_applied[p.torso*6+1]+=sign*t*dy/d;}
    mj.mj_step(model,data);
  }
  frame++;elapsed+=1/bundle.fps;
  if(!Array.from(data.qpos).every(Number.isFinite))throw Error('Нестабильная физика');
  if(frame>=bundle.frames.length){running=false;$('start').textContent='Повтор';status('Цикл завершён');}
  updateMeshes();$('clock').textContent=elapsed.toFixed(2)+' с';
}
function toggle(){if(!bundle)return;if(frame>=bundle.frames.length)reset();running=!running;$('start').textContent=running?'Пауза':'Продолжить';status(running?'Физическая симуляция':'Пауза');}
$('start').onclick=toggle;$('reset').onclick=()=>ready&&reset();
$('bundle').onchange=async e=>{try{if(!ready)throw Error('Дождитесь загрузки модели');const file=e.target.files[0];if(!file)return;if(file.size>120e6)throw Error('Слишком большой экспорт');running=false;install(JSON.parse(await file.text()));}catch(err){status(err.message);}};
addEventListener('keydown',e=>{if(e.target instanceof HTMLInputElement)return;if(allowed.has(e.code)){e.preventDefault();keys.add(e.code);}if(!e.repeat&&e.code==='Space'){e.preventDefault();toggle();}if(!e.repeat&&e.code==='Enter'&&ready)reset();});addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
function animate(now){requestAnimationFrame(animate);const dt=Math.min(.1,(now-last)/1000);last=now;if(running){acc+=dt;try{let steps=0;while(running&&acc>=1/bundle.fps&&steps++<3){acc-=1/bundle.fps;step();}}catch(e){running=false;status(e.message);}}else acc=0;controls.update();renderer.render(scene,camera);}
requestAnimationFrame(animate);init().catch(e=>status('Ошибка загрузки: '+e.message));
