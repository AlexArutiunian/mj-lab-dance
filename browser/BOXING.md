# G1 Boxing — GitHub Pages

Browser port of the separate `boxing_two_player` branch. Two 29-DOF G1 models in one MuJoCo WASM world, original 154→29 tracking actor evaluated twice, keyboard controls and shared physics. Existing WearBench homepage stays intact.

The published page automatically loads `browser/public/boxing/policy.json`.
It contains the original actor from `model_5000.pt` and the reference
`box1_from_82s_g1_50fps.npz`, exported at the original 50 Hz. Both robots use
the same trained actor. The local-file loader remains available for other exports.

Source SHA-256:

- Checkpoint: `29bc9b9d441b86fae5bf2a6b408e4fca34f9090e0f00679076c5e37b3d810fa7`
- Motion: `06758758ab64390931d0831b4fcf4856a416b994b9a3b47f3bfb2cccfff464a4`
- Browser bundle: `06f640b6255981e0f56dd42c84de77649ab11975c525f29a0dd1be2ee8135241`

On the machine that already runs boxing, checkout this browser branch in a separate worktree, activate the original Python environment, and run from its root:

```bash
PYTHONPATH=/path/to/unitree_rl_mjlab python browser/scripts/export_boxing.py \
  --checkpoint /path/to/boxing/model.pt --motion /path/to/boxing/motion.npz \
  --out /tmp/boxing-policy.json
```

Open `boxing.html` on Pages and choose the file. The file is not sent to a server. Optional hosted asset is loaded on page start. To publish it, copy to browser/public/boxing/policy.json and commit if size is below GitHub's file limit and you have publication rights. If ignored, explicitly add the authorized asset; do not commit unrelated local files.

This is a browser prototype, not a numerically verified reproduction. It uses the existing browser G1 MJCF model and a torque PD controller, not identical MJWarp contacts. Check the original training joint order and deploy gains (default exporter uses the bundled G1 mimic configuration). The original actor is loaded with weights_only=True. Browser reset uses the first reference pose, omits root velocity and stops at clip end instead of auto-resetting the motion. Compare against original native simulation before interpreting physics. No physical robot commands.

Pages is built by the existing browser-wearbench workflow, using multi-page Vite input. Local build: use original browser README asset preparation, then npm install, npm test and npm run build. Browser runtime and stability need actual testing with the missing boxing export.
