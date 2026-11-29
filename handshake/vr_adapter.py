"""Quest/WebXR hand tracking -> G1 arm IK -> local handshake simulator.

Run this with the xr_teleoperate Python environment.  It never talks to robot
hardware; its only output is validated UDP joint targets on localhost.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from .frame_transport import DEFAULT_NAME, FrameReader
from .protocol import LIMITS

NOMINAL = np.array([.35, -.18, 0., .87, 0., 0., 0.], dtype=np.float64)


def _external_imports(xr_root: Path, sorter_scripts: Path):
    paths = (xr_root, xr_root / "teleop" / "televuer" / "src", sorter_scripts)
    for path in reversed(paths):
        sys.path.insert(0, str(path))
    from televuer import TeleVuerWrapper
    from teleop.robot_control.robot_arm_ik import G1_29_ArmIK
    return TeleVuerWrapper, G1_29_ArmIK


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=15555)
    p.add_argument("--frame-name", default=DEFAULT_NAME)
    p.add_argument("--xr-root", type=Path, default=Path("/home/al/xr_teleoperate"))
    p.add_argument("--sorter-scripts", type=Path, default=Path(
        "/home/al/Github/icaas4neurohumanoid/experiments/g1_sorter_isaac/scripts"))
    p.add_argument("--fps", type=float, default=30.)
    p.add_argument("--display", choices=("immersive", "ego", "pass-through"),
                   default="ego")
    p.add_argument("--controllers", action="store_true",
                   help="use Quest controllers instead of optical hand tracking")
    args = p.parse_args()
    if not 10 <= args.fps <= 60:
        p.error("--fps must be between 10 and 60")
    TeleVuerWrapper, G1_29_ArmIK = _external_imports(args.xr_root,
                                                     args.sorter_scripts)
    # The upstream IK resolves assets relative to xr_teleoperate/teleop.
    previous_cwd = Path.cwd()
    os.chdir(args.xr_root / "teleop")
    try:
        ik = G1_29_ArmIK()
    finally:
        os.chdir(previous_cwd)
    xr = TeleVuerWrapper(
        use_hand_tracking=not args.controllers,
        binocular=False,
        img_shape=(720, 1280),
        display_fps=args.fps,
        display_mode=args.display,
        # Upstream calls this path "zmq", but render_to_xr writes into its
        # low-latency shared frame buffer; ego/immersive require it enabled.
        zmq=args.display != "pass-through",
        webrtc=False,
        arm_reference_mode="head_yaw",
    )
    frames = FrameReader(args.frame_name)
    limits = np.asarray(LIMITS, dtype=np.float64)
    q = NOMINAL.copy()
    full_q = np.r_[NOMINAL, NOMINAL]
    seq = 0
    dt = 1. / args.fps
    print("[VR] Open https://<laptop-ip>:8012/?ws=wss://<laptop-ip>:8012 in Quest")
    print("[VR] Waiting for hand tracking; output is localhost simulation only")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            deadline = time.monotonic()
            while True:
                tele = xr.get_tele_data()
                active = bool(tele.motion_data_ready)
                if active:
                    solved, _ = ik.solve_ik(
                        tele.left_wrist_pose, tele.right_wrist_pose,
                        current_lr_arm_motor_q=full_q,
                        left_elbow=getattr(tele, "left_elbow_pose", None),
                        right_elbow=getattr(tele, "right_elbow_pose", None),
                    )
                    if solved is not None and np.shape(solved) == (14,) and np.isfinite(solved).all():
                        full_q = np.asarray(solved, dtype=np.float64)
                        target = np.clip(full_q[7:], limits[:, 0], limits[:, 1])
                        # Independent adapter guard in addition to the simulator guard.
                        q += np.clip(target - q, -1.5 * dt, 1.5 * dt)
                payload = json.dumps({"seq": seq, "active": active,
                                      "q": q.tolist()}, separators=(",", ":"))
                sock.sendto(payload.encode(), ("127.0.0.1", args.port))
                seq += 1
                frame = frames.read()
                if frame is not None and args.display != "pass-through":
                    xr.render_to_xr(frame[..., ::-1])  # RGB -> BGR expected upstream
                deadline += dt
                time.sleep(max(0., deadline - time.monotonic()))
                if time.monotonic() - deadline > .5:
                    deadline = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        frames.close()
        xr.close()


if __name__ == "__main__":
    main()
