# G1 Boxing — GitHub Pages

Browser port of the separate `boxing_two_player` branch. Two 29-DOF G1 models in one MuJoCo WASM world, original 154→29 tracking actor evaluated twice, keyboard controls and shared physics. Existing WearBench homepage stays intact.

The boxing checkpoint and NPZ motion were explicitly excluded from Git in the original branch. No substitute weights are provided. The published page can load a local JSON export. To make the demo auto-start-ready for visitors, add the export as `browser/public/boxing/policy.json` (only if you are allowed to publish the weights/data).

On the machine that already runs boxing, checkout this browser branch in a separate worktree, activate the original Python environment, and run from its root:

```bash
PYTHONPATH=/path/to/unitree_rl_mjlab python browser/scripts/export_boxing.py \
  --checkpoint /path/to/boxing/model.pt --motion /path/to/boxing/motion.npz \
  --out /tmp/boxing-policy.json
```

Open `boxing.html` on Pages and choose the file. The file is not sent to a server. Optional hosted asset is loaded on page start. To publish it, copy to browser/public/boxing/policy.json and commit if size is below GitHub's file limit and you have publication rights. If ignored, explicitly add the authorized asset; do not commit unrelated local files.

This is a browser prototype, not a numerically verified reproduction. It uses the existing browser G1 MJCF model and a torque PD controller, not identical MJWarp contacts. Check the original training joint order and deploy gains (default exporter uses the bundled G1 mimic configuration). The original actor is loaded with weights_only=True. Browser reset uses the first reference pose, omits root velocity and stops at clip end instead of auto-resetting the motion. Compare against original native simulation before interpreting physics. No physical robot commands.

Pages is built by the existing browser-wearbench workflow, using multi-page Vite input. Local build: use original browser README asset preparation, then npm install, npm test and npm run build. Browser runtime and stability need actual testing with the missing boxing export.
