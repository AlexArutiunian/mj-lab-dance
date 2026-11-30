"""D415 + InstantHMR. C selects person ROI, R records, F fullscreen, Q exits."""
import argparse
from pathlib import Path
import socket
import struct
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pyrealsense2 as rs
from instanthmr import InstantHMR, resolve_model, JOINT_NAMES, SKELETON_EDGES
from instanthmr.smoothing import PoseFilter
from .sync_tracking import QuestBuffer
from .record_panel import RecordPanel
from .skeleton_view import draw_skeleton
from .frame_transport import FrameWriter
from .quest_controls import Controls

# Compatibility transport for the existing GMR receiver; no MediaPipe inference.
MAP={0:0,2:1,5:2,7:3,8:4,11:5,12:6,13:7,14:8,15:62,16:41,
     17:58,18:37,19:46,20:25,21:42,22:21,23:9,24:10,25:11,26:12,
     27:13,28:14,29:17,30:20,31:15,32:18}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default='medium')
    ap.add_argument('--backend',choices=['instanthmr','fab-l'],default='instanthmr')
    ap.add_argument('--fit',type=int,choices=[1,2],default=2)
    ap.add_argument('--device',default='cuda',choices=['cuda','tensorrt','cpu'])
    ap.add_argument('--frames',type=int,default=0,help='stop after N frames for a smoke run')
    ap.add_argument('--quest',action='store_true',help='match Quest UDP by host receive timestamps')
    ap.add_argument('--record',action='store_true',help='record immediately, including a bounded smoke run')
    ap.add_argument('--preview-fps',type=float,default=15,help='desktop preview rate; tracking remains at camera rate')
    ap.add_argument('--pause-unused-pose',action='store_true',help='skip camera skeleton inference in NORMAL walk/run; preview remains live')
    ap.add_argument('--walk-pose-fps',type=float,default=0,help='reduce unused camera inference only in NORMAL locomotion; 0 disables')
    ap.add_argument('--full-body-port',type=int,default=0,help='optional separate full-body worker input; does not replace the arm stream')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    fab_model=None
    if args.backend=='fab-l':
        if args.device!='cuda':raise ValueError('FAB capture currently requires --device cuda')
        from .fab_adapter import FABAdapter
        print('Loading FAB-L before opening D415...',flush=True)
        fab_model=FABAdapter(fast=True)
        print('FAB-L model ready; opening D415',flush=True)
        args.model='fab-l'
    pipeline=rs.pipeline(); config=rs.config()
    config.enable_stream(rs.stream.color,640,480,rs.format.bgr8,30)
    config.enable_stream(rs.stream.depth,640,480,rs.format.z16,30)
    profile=pipeline.start(config)
    depth_scale=profile.get_device().first_depth_sensor().get_depth_scale()
    intr=profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    rows=[]; recording=args.record; times=[]; n=0;matched=0;last_preview=0.
    panel=RecordPanel();writer=ThreadPoolExecutor(max_workers=1)
    pending=None;last_saved=None;save_error=None;last_status=0.
    last_record_count=0;last_record_seconds=0.
    quest=QuestBuffer() if args.quest else None
    preview_writer=FrameWriter(480,640,name='g1_d415_preview')
    remote=Controls(10084)
    def save_recording():
        nonlocal pending,last_record_count,last_record_seconds
        if not rows:
            panel.saved.set('Запись пуста: кадров нет');return
        batch=rows.copy();rows.clear()
        last_record_count=len(batch);last_record_seconds=(batch[-1][0]-batch[0][0])/1e9
        pending=writer.submit(write_recording,batch)
        panel.saved.set('Сохраняю RGB, depth и Quest. Дождитесь подтверждения.')

    def write_recording(rows):
        out=Path('handshake_runs/instanthmr');out.mkdir(parents=True,exist_ok=True)
        path=out/(time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000:06d}.npz')
        temporary=path.with_suffix('.npz.partial')
        with temporary.open('wb') as output:
          np.savez_compressed(output,timestamp_ns=[r[0] for r in rows],
            joints_camera_m=[r[1] for r in rows],joints_2d=[r[2] for r in rows],
            mhr_params=[r[3] for r in rows],depth_raw=[r[4] for r in rows],
            joint_names=JOINT_NAMES,depth_scale=depth_scale,model=args.model,fit=args.fit,
            backend=args.backend,mhr_params_available=args.backend=='instanthmr',
            camera_timestamp_ms=[r[5] for r in rows],
            rgb_bgr=[r[10] for r in rows],
            person_roi=[r[11] for r in rows],
            quest_receive_ns=[r[6] for r in rows],quest_sequence=[r[7] for r in rows],
            quest_values=[r[8] for r in rows],quest_valid=[r[6]>=0 for r in rows],
            synchronization='nearest host monotonic arrival; max skew 50ms; no sensor clock calibration',
            intrinsics=[intr.fx,intr.fy,intr.ppx,intr.ppy],
            camera_timestamp_domain=[r[9] for r in rows])
        temporary.replace(path)
        print('Saved',path,flush=True)
        return path
    try:
        if fab_model is not None:
            model=fab_model;model.set_intrinsics(intr.fx,intr.fy,intr.ppx,intr.ppy)
        else:
            model=InstantHMR(resolve_model(args.model,args.fit),device=args.device,
                focal=intr.fx,max_batch=1,pose_filter=PoseFilter('one-euro'))
        print('Provider:',model.provider,flush=True)
        if args.device!='cpu' and model.provider=='CPUExecutionProvider':
            raise RuntimeError('GPU requested but ONNX fell back to CPU; check CUDA/cuDNN paths')
        cv2.namedWindow('InstantHMR D415',cv2.WINDOW_NORMAL)
        cv2.resizeWindow('InstantHMR D415',1280,960)
        cv2.namedWindow('InstantHMR human skeleton',cv2.WINDOW_NORMAL)
        cv2.resizeWindow('InstantHMR human skeleton',1440,800)
        align=rs.align(rs.stream.color)
        box=np.array([0,0,640,480],np.float32)
        print('C: select person, R: record, F: fullscreen, Q: exit',flush=True)
        from .camera_budget import CameraBudget
        budget=CameraBudget();last_inference=-float('inf');cached_persons=[];elapsed=0.
        fps_start=time.perf_counter()
        while not args.frames or n<args.frames:
            frames=align.process(pipeline.wait_for_frames())
            color=frames.get_color_frame(); depth=frames.get_depth_frame()
            if not color or not depth: continue
            capture_ns=time.monotonic_ns()
            image=np.asanyarray(color.get_data()).copy()
            raw_image=image.copy() if recording else None
            tick=time.perf_counter()
            preview_due=tick-last_preview>=1/args.preview_fps
            reduced_rate=budget.rate(tick,recording,args.walk_pose_fps)
            suspended=args.pause_unused_pose and budget.suspended(tick,recording)
            inferred=not suspended and (not reduced_rate or tick-last_inference>=1/reduced_rate)
            if inferred:
                cached_persons=model.predict(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),box[None],timestamp=tick)
                elapsed=(time.perf_counter()-tick)*1000;times.append(elapsed);last_inference=tick
            persons=[] if suspended else cached_persons;n+=1
            quest_row=quest.nearest(capture_ns) if quest else None
            matched+=quest_row is not None
            if persons:
                p=persons[0]
                if inferred and quest_row is not None:
                    payload=np.concatenate([quest_row[3],p.joints_3d_cam.reshape(-1)]).astype('<f4')
                    sock.sendto(struct.pack('<Q',capture_ns)+payload.tobytes(),('127.0.0.1',15557))
                    if args.full_body_port:
                        sock.sendto(struct.pack('<Q',capture_ns)+payload.tobytes(),('127.0.0.1',args.full_body_port))
                xyz=p.joints_3d_local.copy()
                frame=np.zeros((33,5),np.float32)
                frame[:,3:]=1
                for dst,src in MAP.items():frame[dst,:3]=xyz[src]
                if inferred:sock.sendto(frame.astype('<f4').tobytes(),('127.0.0.1',15556))
                pts=p.joints_2d.astype(int)
                for a,b in SKELETON_EDGES:
                    cv2.line(image,tuple(pts[a]),tuple(pts[b]),(70,240,120),2)
                depth_image=np.asanyarray(depth.get_data())
                for joint,label in [(62,'L'),(41,'R')]:
                    x,y=pts[joint]
                    if 2<=x<638 and 2<=y<478:
                        samples=depth_image[y-2:y+3,x-2:x+3]*depth_scale
                        samples=samples[(samples>.3)&(samples<4)]
                        valid=len(samples)>=12 and np.std(samples)<.04
                        color_value=(0,230,80) if valid else (0,0,255)
                        text_value=f'{label} {np.median(samples):.2f}m' if valid else f'{label} depth invalid'
                        cv2.circle(image,(x,y),8,color_value,2)
                        cv2.putText(image,text_value,(x+10,y),cv2.FONT_HERSHEY_SIMPLEX,.45,color_value,1)
                if preview_due and inferred:
                    canvas=draw_skeleton(xyz,SKELETON_EDGES)
                    cv2.imshow('InstantHMR human skeleton',canvas)
                if recording:
                    rows.append((capture_ns,p.joints_3d_cam.copy(),
                        p.joints_2d.copy(),p.mhr_params.copy(),np.asanyarray(depth.get_data()).copy(),
                        color.get_timestamp(),quest_row[0] if quest_row else -1,
                        quest_row[1] if quest_row else 0,
                        quest_row[3] if quest_row else np.full(177,np.nan,np.float32),
                        str(color.get_frame_timestamp_domain()),raw_image,box.copy()))
            cv2.rectangle(image,tuple(box[:2].astype(int)),tuple(box[2:].astype(int)),(255,180,50),2)
            model_label='FAB-L' if args.backend=='fab-l' else f'{args.model} fit{args.fit}'
            text='WALK NORMAL | skeleton OFF | camera LIVE' if suspended else (f'WALK NORMAL | camera pose {reduced_rate:.0f}Hz | R full-rate record' if reduced_rate else f'{model_label} | {elapsed:.1f} ms model | C select | R record')
            cv2.putText(image,text,(8,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            if quest:
                sync_text=(f'Quest delta={(quest_row[0]-capture_ns)/1e6:+.1f}ms'
                           if quest_row else 'Quest WAIT / stale - not fused')
                cv2.putText(image,sync_text,(8,48),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,255),1)
            if pending is not None and pending.done():
                try:
                    last_saved=str(pending.result().resolve());save_error=None
                    panel.saved.set('СОХРАНЕНО: '+last_saved)
                except Exception as error:
                    save_error=str(error);panel.saved.set('ОШИБКА СОХРАНЕНИЯ: '+str(error))
                pending=None
            seconds=(capture_ns-rows[0][0])/1e9 if rows else 0.
            action=panel.update(recording,len(rows),seconds,quest_row is not None,pending is not None)
            for command,desired,_,_ in remote.read():
                if command!=2:continue
                if desired==1 and not recording and pending is None:action='start'
                elif desired==0 and recording:action='stop'
            if recording:
                cv2.rectangle(image,(0,55),(640,95),(0,0,180),-1)
                cv2.putText(image,f'REC {seconds:.1f}s | {len(rows)} frames',(12,83),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2)
            if preview_due:
                preview_writer.write(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                cv2.imshow('InstantHMR D415',image);last_preview=time.perf_counter()
            if n%30==0:
                now=time.perf_counter()
                print(f'frames={n} model median={np.median(times[-30:]):.1f}ms capture+display={30/(now-fps_start):.1f}FPS',flush=True)
                if quest:print(f'Quest paired frames: {matched}/{n}',flush=True)
                fps_start=now
            key=cv2.waitKey(1)&255
            if key==ord('c'):
                x,y,w,h=cv2.selectROI('InstantHMR D415',image,False)
                if w>20 and h>20:box=np.array([x,y,x+w,y+h],np.float32)
            if action=='start' or (key==ord('r') and not recording and pending is None):
                recording=True;print('REC True',flush=True)
            elif action=='stop' or (key==ord('r') and recording):
                recording=False;print('REC False',flush=True);save_recording()
            if key==ord('f'):
                full=cv2.getWindowProperty('InstantHMR D415',cv2.WND_PROP_FULLSCREEN)
                for window in ['InstantHMR D415','InstantHMR human skeleton']:
                    cv2.setWindowProperty(window,cv2.WND_PROP_FULLSCREEN,0 if full==1 else 1)
            if key in (27,ord('q')) or action=='quit':break
            if time.monotonic()-last_status>=.15:
                state=dict(timestamp=time.monotonic(),recording=recording,saving=pending is not None,
                           frames=len(rows) if recording else last_record_count,
                           seconds=seconds if recording else last_record_seconds,saved=last_saved,error=save_error)
                temporary=Path('/tmp/g1_d415_record_state.json.tmp')
                temporary.write_text(json.dumps(state));temporary.replace('/tmp/g1_d415_record_state.json')
                last_status=time.monotonic()
    finally:
        pipeline.stop();sock.close();cv2.destroyAllWindows()
        if quest:quest.close()
        remote.close();preview_writer.close()
        save_recording()
        writer.shutdown(wait=True)
        panel.close()


if __name__=='__main__':main()
