"""Record a single person's RGB-D skeleton. R toggles recording, Q exits."""
import argparse
from pathlib import Path
import time
import socket

import cv2
import mediapipe as mp
import numpy as np
import pyrealsense2 as rs

EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),
         (23,24),(23,25),(25,27),(24,26),(26,28),(27,29),(29,31),
         (28,30),(30,32),(15,19),(16,20)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('handshake_runs/capture'))
    p.add_argument('--list', action='store_true')
    p.add_argument('--robot-port', type=int, default=15556)
    args = p.parse_args()
    devices = list(rs.context().query_devices())
    if args.list or not devices:
        for d in devices:
            print(d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number))
        if not devices:
            print('RealSense not connected. Connect D415 via USB 3.')
        return
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(cfg)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    rows, recording = [], False
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    origin = time.monotonic_ns()
    last_ms = -1
    cv2.namedWindow('D415 skeleton', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('D415 skeleton', 1280, 960)
    cv2.namedWindow('Human skeleton - 3D projections', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Human skeleton - 3D projections', 1440, 800)

    def save():
        if not rows:
            return
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / (time.strftime('%Y%m%d-%H%M%S') + '.npz')
        np.savez_compressed(path, timestamp_ns=np.array([r[0] for r in rows]),
            camera_timestamp_ms=np.array([r[1] for r in rows]),
            image_landmarks=np.stack([r[2] for r in rows]),
            xyz_camera_m=np.stack([r[3] for r in rows]),
            model_world_m=np.stack([r[4] for r in rows]),
            edges=np.array(EDGES), coordinate_frame='camera: x right, y down, z forward',
            schema='mediapipe_pose_33', depth_scale=scale)
        print(f'Saved {len(rows)} frames: {path}', flush=True)
        rows.clear()

    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                frames = align.process(pipeline.wait_for_frames())
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth:
                    continue
                bgr = np.asanyarray(color.get_data()).copy()
                raw = np.asanyarray(depth.get_data())
                stamp = time.monotonic_ns()
                ms = max(last_ms + 1, (stamp-origin)//1_000_000)
                last_ms = ms
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), int(ms))
                lm = np.full((33,5), np.nan, np.float32)
                xyz = np.full((33,3), np.nan, np.float32)
                world = np.full((33,3), np.nan, np.float32)
                intr = color.profile.as_video_stream_profile().intrinsics
                if result.pose_landmarks:
                    for i, (v,w) in enumerate(zip(result.pose_landmarks[0],result.pose_world_landmarks[0])):
                        lm[i] = [v.x,v.y,v.z,v.visibility,v.presence]
                        world[i] = [w.x,w.y,w.z]
                        x,y = round(v.x*640),round(v.y*480)
                        if 0<=x<640 and 0<=y<480 and min(v.visibility,v.presence)>.5:
                            patch=raw[max(0,y-2):y+3,max(0,x-2):x+3]*scale
                            valid=patch[(patch>.2)&(patch<5.)]
                            if valid.size:
                                xyz[i]=rs.rs2_deproject_pixel_to_point(intr,[x,y],float(np.median(valid)))
                    for a,b in EDGES:
                        if min(lm[a,3],lm[b,3])>.5:
                            pa=tuple((lm[a,:2]*[640,480]).astype(int))
                            pb=tuple((lm[b,:2]*[640,480]).astype(int))
                            cv2.line(bgr,pa,pb,(0,230,80),2)
                if recording:
                    rows.append((stamp, color.get_timestamp(),lm,xyz,world))
                if result.pose_landmarks:
                    sock.sendto(np.asarray(np.c_[world,lm[:,3:5]],dtype='<f4').tobytes(),
                                ('127.0.0.1',args.robot_port))
                cv2.putText(bgr, f'{"REC" if recording else "READY"}  R record/stop  Q quit',
                            (12,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255) if recording else (255,255,255),2)
                cv2.imshow('D415 skeleton',bgr)
                canvas=np.full((800,1440,3),24,np.uint8)
                for panel,(ax,ay,label) in enumerate([(0,1,'Front'),(2,1,'Side'),(0,2,'Top')]):
                    cv2.putText(canvas,label,(panel*480+20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(240,240,240),2)
                    for a,b in EDGES:
                        if not np.isfinite(world[[a,b]]).all() or min(lm[a,3],lm[b,3])<.3:
                            continue
                        points=[]
                        for i in (a,b):
                            points.append((int(panel*480+240+world[i,ax]*300),
                                           int(400+world[i,ay]*300)))
                        cv2.line(canvas,*points,(80,230,160),3)
                        for point in points: cv2.circle(canvas,point,5,(230,230,230),-1)
                cv2.imshow('Human skeleton - 3D projections',canvas)
                key=cv2.waitKey(1)&255
                if key==ord('r'):
                    recording=not recording
                    if not recording:
                        save()
                if key==ord('f'):
                    full=cv2.getWindowProperty('D415 skeleton',cv2.WND_PROP_FULLSCREEN)
                    for window in ('D415 skeleton','Human skeleton - 3D projections'):
                        cv2.setWindowProperty(window,cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_NORMAL if full==cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN)
                if key in (ord('q'),27):
                    break
    finally:
        pipeline.stop()
        sock.close()
        cv2.destroyAllWindows()
        save()


if __name__=='__main__':
    main()
