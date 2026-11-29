"""Desktop MuJoCo viewer plus a clean offscreen feed for TeleVuer/WebXR."""
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.offscreen_renderer import OffscreenRenderer

from .frame_transport import FrameWriter


class VrMujocoViewer(NativeMujocoViewer):
    def __init__(self, env, policy, frame_name, frame_rate=30.0):
        super().__init__(env, policy, frame_rate=frame_rate,
                         enable_perturbations=False)
        self.frame_name = frame_name
        self.xr_renderer = None
        self.frame_writer = None

    def setup(self):
        super().setup()
        cfg = self.env.unwrapped.cfg.viewer
        self.xr_renderer = OffscreenRenderer(
            self.env.unwrapped.sim.mj_model, cfg, self.env.unwrapped.scene)
        self.xr_renderer.initialize()
        self.frame_writer = FrameWriter(cfg.height, cfg.width, self.frame_name)

    def sync_env_to_viewer(self):
        super().sync_env_to_viewer()
        self.xr_renderer.update(self.env.unwrapped.sim.data)
        self.frame_writer.write(self.xr_renderer.render())

    def close(self):
        if self.frame_writer is not None:
            self.frame_writer.close()
            self.frame_writer = None
        if self.xr_renderer is not None:
            self.xr_renderer.close()
            self.xr_renderer = None
        super().close()
