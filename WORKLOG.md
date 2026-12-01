# Worklog

## 2026-12-01 — voice on .109, wireless Quest transport

- Replaced ADB reverse voice dependency with paired native Wi-Fi HTTP; retained
  ADB only for APK management/one-time private pairing. Installed new APK and
  removed old reverse8791. Observed HTTP200 from headset and18 subsequent native
  polls after installation; no human microphone capture or physical world reset.
- Kept existing Whisper/Supertonic/qwen38-fable workers on.109, moved NPC brain
  and gateway there too. Laptop now only SSH transport + signed state relay,
  measured~12MB and no model/GPU loads. No firewall/admin changes required.
- Migrated budget history without reset and protected remote key/private IPC
  identity. APK key scan PASS.81 targeted tests, native build and --check pass.
  Placement, paths and limitations: handshake/NPC_REMOTE_VOICE_RU.md.

## 2026-12-01 — fix incomplete NPC selection and hidden Quest errors

- Confirmed user's report was Quest-side; PC telemetry alone did not diagnose it.
  Local LLM/STT/TTS services healthy. Detected missing ADB voice reverse during
  runtime checks; restoring that transport does not restart the world.
- Added scene-derived NPC catalog and dynamic bounded personas, excluding human
  players. Visual bartender and sports NPCs can speak without changing their
  physics/control. Existing qualified walker turn/arm reference paths retained.
- Native APK now preserves actionable backend errors for8s instead of masking
  them as API/local failures, names the selected NPC and adds an FPV aim marker.
- Built updated APK;72 targeted tests pass. No world restart or APK installation
  performed yet because the user previously asked to preserve the live session.

## 2026-12-01 — actual GPT-Live voice API smoke

- Corrected prior scope: Luna text test was not a Live voice test. Added an
  explicit, bounded synthetic-audio Live smoke with external key and shared
  persistent ledger; not part of application startup.
- Initial pre-Upgrade HTTP403 recorded as no session created. Server-side
  WebSocket client without Origin then passed input+output audio/transcript
  and confirmed graceful close: final usage10s, estimated $0.008333334.
- Live output: «Привет! Да, слышу.»;362240 bytes PCM16/16kHz. No backend calls
  or human microphone. Quest Live streaming integration remains pending.

## 2026-12-01 — native voice inside the existing Quest application

- Added AudioRecord/AudioTrack, JNI/native voice controls and microphone
  permission only upon RECORD, with stop/cancellation on pause/end. Head focus
  selects a NPC; the conversation retains it while looking at the app controls.
- Connected default district Quest launcher, world-aware worker and ADB reverse.
  New APK chosen and checked at next normal launch, no installation/restart now.
  Voice-worker failure cannot terminate the physical world.
- Built isolated SDK copy offline, arm64 debug APK SHA256
  52a36c6b6a621fea671b3da32ea1d88cfd9cb2ee219d92070fd02e98df2ddef8.
  Decompressed APK scanned for real external key: absent. 61 targeted tests pass,
  including existing desktop LAN regressions. Real Quest mic/speaker test pending
  disconnected hardware; neural gestures and GPT-Live unchanged/planned.

## 2026-12-01 — isolated NPC conversation branch

- Implemented local-first voice browser workbench and an optional bounded Luna
  text backend. Key read from external file without executing dotenv content;
  no secrets/transcripts persisted in repository or server logs. Shared local
  Git exclusions also protect env files in other worktrees.
- Started existing remote voice/LLM user services and local SSH forwarders;
  verified actual model qwen38-fable:q5, local TTS->ASR, and one explicitly
  authorized API smoke: 131 input/36 output, estimated $0.0000311.
- Added optional authenticated loopback focus/state IPC and SONIC attention
  with local arm-reference fallback. Never changed live robot state or restarted
  the user's world. Head direction uses existing Quest telemetry when fresh.
- 41 targeted/regression tests pass; headless Chrome text/playback and fake
  microphone release checked. Separate physical turn+gesture15s and shared
  world1s smoke pass no falls/warnings; CPU exceeds20ms, no realtime claim.
- ECHO-G/ProAct source/weights/licensing blockers documented. No heavy
  downloads, learned gesture inference, Live session or Quest hardware test.
  Reproduction and limits: handshake/NPC_CONVERSATION_RU.md.

## 2026-08-25

- Confirmed the real deploy segment is `RB + Y`, `dance1_subject2_16s_faststart`, 16.24 s.
- Proved by motion-field matching that the short recut corresponds to full-motion interval 20.50..36.72 s, with small export rounding.
- Replaced transient-angle failure detection with pelvis/torso floor-level detection held for 0.50 s.
- Added motion start offset support to the local MJLab checkout.
- Added batched wear checkpoints, torque scaling and health overlays.
- Recorded diagnostic falls, then invalidated their scientific interpretation after healthy batches also fell.
- Measured batch-size dependence and tested larger environment spacing.
- Tested shared local origins; healthy 64-world batch still diverged and produced 10 falls.
- Added simulator quality gates that abort contaminated batched experiments.
- Established one-world-per-process as the reference execution path.
- Started repository/documentation cleanup for external review.
- Added reproducible tests, doctor command, Git repository and initial commit.
- Recomputed the load profile from the exact deploy-matched recut: right knee ranked first, left knee second.
- Added independent-process paired trial orchestration with multi-GPU scheduling and Wilson confidence intervals.
- Audited MuJoCo transmission indexing and found that earlier derating used joint-list indices as actuator IDs. Marked all earlier worn outcomes superseded.
- Added a shared `actuator_trnid` mapping layer and tests for reordered, missing and duplicate transmissions.
- Re-logged the exact deploy baseline with aligned torque, DOF, actuator-name and force-range telemetry. Right knee remained the highest load proxy: peak 113.56 Nm against a 139 Nm limit.
- Re-ran corrected exact-start checkpoints: 0, 100k and 500k completed; conditional 1M/right-knee 0.3x fell at 2.76 s.
- Re-ran exact-start dose points: right-knee 0.8x and 0.5x completed, while 0.3x fell.
- Demonstrated that uncalibrated reset perturbations can make healthy trials fall around 8--10 s. These trials are now treated as robustness stress tests and excluded from wear statistics by the healthy gate.
- Isolated reset channels: small XY-only, yaw-only and joint-only offsets each completed for seed 1; failures require some combined offsets and represent a nonlinear robustness boundary.
- Added explicit `deploy_exact` versus `stress_jitter` result classification.
- Passed a five-process `deploy_exact` healthy regression gate on seeds 1--5 with 5/5 successful and no floor-level falls.
- Superseded the 5/5 smoke conclusion after larger exact-start sweeps produced intermittent healthy floor-level falls around 8--11 s.
- Fixed healthy scale 1.0 mutating `actuator_forcelimited`; healthy runs now leave the model and CUDA graph untouched.
- Restored the original fixed-batch ONNX/direct CUDA binding for single-world runs and rejected duplicate workers on one physical GPU.
- Added explicit CUDA synchronization at MJWarp-observation/ORT-input and ORT-output/MJWarp-action boundaries. Targeted failing seeds improved, but a larger gate still failed; the simulator incident remains unresolved.
- Qualified CPU MJWarp physics with ONNX `CPUExecutionProvider`: 100 fresh processes on seeds 1--100 completed 100/100 with zero falls and identical trajectory extrema.
- Set CPU as the default independent-trial reference and labeled GPU evidence unqualified pending CPU trajectory equivalence.
- Re-ran corrected conditional checkpoints on the CPU reference: healthy, 100k/0.9159x and 500k/0.6085x completed; conditional 1M/0.3x fell at 2.90 s.
- Added per-step CPU/GPU forensic traces for observations, actions, state,
  controls, contacts, constraints and solver iterations.
- Demonstrated same-seed GPU self-divergence around control steps 44--50;
  Newton and CG are both affected, while PGS is unsupported in MJWarp 3.5.0.
- Implemented the Unitree native MuJoCo deploy loop with the exact ONNX,
  deploy observations, 50 Hz policy and 500 Hz torque-level PD control.
- Qualified native MuJoCo with 100 fresh processes: 100/100 completed, zero
  falls, identical minimum pelvis/torso and final-root metrics.
- Added realtime native viewing with health/torque-scale overlay and per-joint
  torque capability controls. Right-knee scales 1.0, 0.8 and 0.5 completed;
  scale 0.3 produced a held floor-level fall at 3.74 s.

## 2026-11-28: sorter arm IK for Quest + D415

Added an adapter to the existing xr_teleoperate G1_29_ArmIK without changing
its source. Corrected inverse camera extrinsics, mapped human limb directions
to G1 lengths, and derived wrist axes from tracked fingers. Legs/base stay
fixed in this kinematic mode. Added recorded replay, RGB/front/side rendering,
live localhost transport and native Quest frame publication. Two coordinate
regressions pass; isolated UDP smoke returned 30/30 finite commands with median
7.74 ms and p95 14.99 ms. The 121-frame recorded interval passes joint limits;
metrics, input paths and IK hash are stored locally. A 7.93 s, 30 FPS comparison
video was rendered and visually inspected. Live human movements remain
unverified because the connected headset was not sending active tracking.
Reproduction and limitations: handshake/SORTER_IK_RU.md. No change to the dance
pipeline; recordings and generated media remain local.

## 2026-11-28: full-body follow-up

Preserved the running arm-only capture and Quest video. Added a separate
full-body path: torso-relative sorter arm IK, camera legs and 3-DOF waist
through GMR, stock Inspire five-finger URDFs and the sorter's DexPilot solvers.
Added same-frame yaw/translation alignment for a recentered Quest space;
the regression keeps forward reaches unchanged under a 69-degree recenter.
Independent 0.2 rad waist commands reproduce all three axes within 1e-5 rad.
The 121-frame local composition is finite and respects all joint ranges.
Inspected source/front/side comparisons and rendered a 7.93 s 30 FPS video.
Isolated full-path transport test returned 30/30 finite upper-body commands
and a 1280x720 MuJoCo frame; upper solver median/p95 was 32.01/43.35 ms.
Live human validation and dynamic balance/contact validation remain pending.
Depth is used for calibration/recording, not fused into the leg pose network.
Details and commands: handshake/FULL_BODY_RU.md.

## 2026-11-28: Quest capture dashboard

Added the live D415/skeleton preview alongside two independent orbit cameras
in the existing 1280x720 Quest video stream. Added native record start/stop,
per-view rotation, zoom and reset buttons. Input uses OpenXR hand tracking aim
and index pinch; controllers and thumbsticks remain supported. Built and
installed the updated APK, confirmed two hand trackers and video receipts.
An isolated short recording command test saved 17 frames locally; status
acknowledges actual capture and completed saving. A view-1 orbit command
changed view 1 while view 2 stayed unchanged; reset restored both cameras.
Six coordinate/control/synchronization tests pass. Native pinch still needs
the operator's physical check. Updated run was restarted with clean shared
memory readers and the existing video reconnect loop.

Follow-up: fixed crashes from Android/OpenXR lifecycle assertion ordering and
double TinyUI shutdown; renamed the installed app G1 Teleop. Corrected the VR
control layout using TinyUI's actual 500 texels/metre. Video and all nine
buttons have disjoint rectangles; controls are also 4 cm in front of video.
Removed SDK debug skeleton/axes from the dashboard render. APK rebuilt,
installed and explicitly launched. In-headset visual stability still needs
operator confirmation; numeric non-overlap does not establish that result.

Font follow-up: logcat showed zero loaded glyphs: the old apk://font host
pointed at a system APK without efigs.fnt. Bundled the SDK font/atlas in the
application res/raw and loaded apk:///res/raw/efigs.fnt explicitly. Rebuilt,
installed and reopened G1 Teleop; logcat confirms font and atlas load success.
Upper-body tracking was not disabled: paired camera/Quest samples and solver
updates were observed; only the SDK debug skeleton rendering had been removed.

## 2026-11-28: two-recording retargeting comparison

Audited the 57.01 s and 19.87 s local recordings (961 + 335 paired frames).
Added an opt-in stabilized candidate and a full-body workspace to the existing
sorter IK. Added lifted-foot orientation with a kinematic support blend and
safe recovery from upstream IK failure. Removed DexPilot bound relaxation.
Both candidate trajectories are finite and respect joint ranges. Fluctuation
proxy decreases 19–33% for arms and 30–46% for legs. Left upper-arm/torso
penetration frames decrease from 73 to 7 and 297 to 17; remaining penetration
depths reach 3.4/2.8 mm, so geometric interaction is not considered solved.
Ten regression tests pass. Rendered the same source intervals and viewpoints
for current/proposed comparison; the live process remains unchanged.
Systematic torso orientation bias and dynamic balance are not resolved here.
Methods, limitations and commands: handshake/RETARGET_REVIEW_RU.md.

After the operator requested activation, restarted only sorter IK and the body
viewer with stabilization/fullbody-workspace/lifted-foot flags. Kept the D415
capture and recorder running; video reconnect uses the new shared memory.
Both replacement processes initialized. Quest was absent from ADB and not
providing paired tracking at the activation check; live human validation remains
pending until its stream returns.
2026-11-28: Inspected operator live telemetry rather than zero-lag replay.
Found fixed 300 ms buffering skipped most physical steps for late references
(median age ~150 ms, p95 ~194 ms, median physics ~11 Hz). Added ReferenceClock
with 250 ms target minimum and availability-driven extension, monotonic motion
time, gradual catch-up and continued physical control on held buffered targets.
Added per-tick input-age/effective-delay telemetry and hot delay setter with ack.
Nine tests pass. A delayed real-time UDP replay (150 +/-20 ms) ran ~50 Hz after
warmup without fall, actual reference lag ~335..368 ms (early transient 415 ms).
Caught and fixed a NumPy integer telemetry serialization error in the first test.
Restarted physical worker/dashboard only; capture and saved files stayed intact.
Quest is currently absent from USB and unreachable at its Wi-Fi address, so
new operator validation remains pending. See handshake/ADAPTIVE_DELAY_RU.md.

2026-11-28: Investigated SONIC and TWIST2 using official repositories/model cards.
Downloaded only SONIC Low Latency ONNX encoder/decoder/config/license, recorded
hashes. Implemented experimental simulation hosts; SONIC's first generic-XML
host failed neutral hold, then corrected to training Rev1.0 model and armature.
Neutral holds pass. Compared full equal reference intervals at pre-step timestamps.
SONIC MAE 0.1037/0.1393 rad vs Proto 0.1633/0.2274; both 0/2 falls. SONIC
final drift 0.088/3.487 m remains a material limitation. TWIST2 fell on both;
did not promote it to the live view. Enabled SONIC as default live backend.
Separated physics ownership from renderer snapshots, verified ~50 Hz control
in a 6 s UDP recording test. Added readable checker floor, gradient sky and
non-colliding origin markers. Scene regression and existing buffer/control
tests: 6 passed. Optimized native Quest JPEG using ARM NEON and O3 for stb;
rebuilt/installed APK, observed 29.1..29.5 FPS ACKs at unchanged 1280x720,
quality 72. NEON alone in debug was slower and was replaced by optimized build.
Operator live validation of SONIC is still pending; 300 ms reference delay remains.

2026-11-28: Implemented general-policy live physics in the Quest dashboard.
Added buffered G1 pose transport, name-based joint mapping, finite/monotonic
checks, SLERP and no extrapolation; retained native recording and camera controls.
Kept physical dynamics separate from geometric preview. General ONNX weights
unchanged; no single-clip checkpoint is used. Stopped only the owned server
single-clip experiment process tree after the operator clarified the goal.
Started FAB capture, sorter IK, live physics, dashboard and Quest sender.
Five tests pass; direct 50-step smoke and 6 s recorded transport test passed,
283 physical steps, median ONNX 2.02 ms. Quest acknowledged video at 18..21 FPS.
At check time no active paired Quest tracking; human live validation pending.
Known general-tracker drift is not fixed by the display integration.

2026-11-28: Fixed FAB fast-export compatibility using ORT BASIC folding,
shape inference, static sequence lowering and upstream scatter-add lowering.
Built TensorRT BF16 engine in 109 s; 40-frame run measured 24.41 FPS (40.97 ms)
with all frames detected. Matched 20 frames against compiled Torch: mean XYZ
component difference 2.50 mm, max 15.19 mm. Preserved patch and preparation tool.
Ran general G1 tracker in actual MuJoCo physics on two recorded clips. No
sustained fall, but record1 drifted 2.59 m in 8 s; this is not accepted as
high-quality tracking. Saved measured rollouts, metrics and comparison video.
Uploaded only the local reference CSV and launcher to the authorized 5090
server under /mnt/data, and launched conversion/smoke/5k PPO sequence on GPU1.
Fixed server launcher GPU-list CLI syntax and default wandb login dependency;
logging is local TensorBoard with WANDB_MODE=disabled. Two-iteration smoke
passed and main training was observed at 8/5000, GPU1 975 MiB / 41 C.
No trained-policy success claimed. Live capture is stopped at the operator's request.

2026-11-28: Audited the recorded-reference contract for physical tracking.
Measured timestamps/root ranges on both candidate recordings and inspected
local BeyondMimic command/action interfaces. Reviewed the official ProtoMotions
G1 tracker, ONNX metadata and MuJoCo runner. Documented conversion needs,
160 ms future-context caveat and hand-model mismatch. No general-tracker
rollout or new physical-policy training claimed; see PHYSICAL_TRACKING_RU.md.

2026-11-28: Installed isolated FAB-L environment and verified downloaded weights.
Public SAM3D config copy matches the original repository's public Git blob ID.
Recorded-frame eager and compiled runs detected every sampled frame (8 and 20),
with median 3.49 and 8.65 FPS. Installed pinned TensorRT engine dependencies and
started batch-one BF16 engine export/build. No claim of live 30 FPS; SMPL fit is
disabled. Added FAB capture adapter and launcher; syntax checks pass, live
adapter has not yet been activated. See handshake/FAB_L_RU.md.

2026-11-28: Quest front camera defaults verified visually; 720p sender ACK ~29 FPS. Jitter review rejected PCHIP, spline and causal-filter candidates because physical acceleration did not consistently improve. Reserve clock remains opt-in after mixed two-clip results. 10 focused tests pass. Live jitter remains unresolved; see handshake/JITTER_REVIEW_RU.md.

2026-11-28: Squat replay (504 frames) exposed duplicate ankle-height override: foot geometry reached -49.7mm below floor. Removed override, preserved GMR geometry grounding, retained raised-heel orientation, fed real sorter arms to collision IK, and added previous-pose prior cost20. Largest left-hip frame jump 30.68 ->14.84deg; knee flexion retained. 17 focused tests pass. Geometric validation only; see handshake/SQUAT_FIX_RU.md.
Squat physics follow-up: complete 33.7s SONIC replay, old and fixed reference, 1686 steps each, 0 falls in both. Joint MAE vs each own reference 0.13777 ->0.11616rad; not an independent human-motion accuracy measurement. Local provenance/hashes and trajectories saved under handshake_runs/squat_review. Quest delivery recovered ~29FPS after restoring performance profile.

2026-11-28: Added neural SONIC joystick navigation (POSE/WALK/RUN), asynchronous 5Hz planner, continuous 50Hz body controller, velocity timeout/ramping and pose return alignment. Added dynamic 24-DOF Inspire hands with named 29-DOF body maps; physical hand payload +0.3836kg. USB video/controls/tracking via ADB forward/reverse, reconnecting shared-memory readers, IK frame rejection/rollback. Quest APK built and installed. 19 pytest +5 GMR tests pass; 20s walk, 20s fast run up to1.6m/s, 24s async CUDA transition test had zero falls/warnings. 1192 ticks/24s in async CUDA test; USB ACK ~29.5FPS. See handshake/NAVIGATION_RU.md for limits and local receipts.

2026-11-28 live acceptance correction: operator reports Quest frozen. Decoded JPEG ACK alone was insufficient. Added G1ST texture-upload/XR-tick telemetry, VIDEO LIVE clock, conditional texture rebinding; APK rebuilt/installed. Measured decoded ~29.5FPS while XR ticks=0 and uploaded sequence=0; Android focus belongs to Guardian/SensorLock. Live acceptance pending wearer/system dialog, no claim of resolved display freeze. Three focused USB/restart tests pass. Physical monitor reported dark; xrandr showed active HDMI at1920x1080/60 with normal framebuffer; signal refresh did not resolve it. User asked to leave monitor and resume Quest; no further display changes.

Quest follow-up: operator clarified they had exited the application and could not find it in the menu. G1 Teleop is enabled and has a launcher activity; it belongs to Library/Unknown Sources. Relaunched via ADB. Now decoded297/uploaded296, texture age27ms, XR ticks815: rendering is active. Earlier Guardian/SensorLock diagnosis did not establish a fault; zero XR after leaving the app was expected.

2026-11-28 reboot restart: restored capture/sorter/physics/dashboard/USB bridge. Fixed USB launcher boot race: ADB can appear before Android input service; now waits for sys.boot_completed. After launch measured sent439/uploaded438, XR ticks1615, texture age27ms, ~29FPS. bash syntax check passes.

2026-11-28 hands-only correction: operator has no controllers and reported a controller requirement. Changed handtracking feature to required=true (Hands Only per Meta docs), verified merged APK manifest, built/installed/launched. Added pinch-held directional UI pads with release/lost-ray zero command; POSE remains default. No physical-display changes. Interactive wearer confirmation remains pending; do not infer success solely from JPEG or XR counters.

2026-11-28 operator acceptance: user clarified there was no actual controller-required prompt (only a guess), then reported the current Quest application working. Do not claim a proven controller/manifest root cause. Preserve current running build/processes; no diagnostic test screen or further restarts were performed after confirmation.

2026-11-28 wireless correction: user needs to move away into D415 view; USB tether is unsuitable. Stopped USB launcher/bridge and removed ADB forward10082/reverse10085. Video now TCP10.42.0.1 ->10.42.0.119:10082; native peer-IP routing restores UDP controls/tracking. Wi-Fi is primary; added run_quest_wifi.sh (bash syntax check passes). No camera/policy restart. Cable-unplug behavior awaits wearer test; do not equate received JPEG ACK with active XR display.

2026-11-28 experimental world: composed two furnished MolmoSpaces ProcTHOR train_3 houses with ceilings, street, portable objects and a 0.2kg parcel. Restored static entrance door/handle joints from upstream MJCF, removed duplicate infinite floor planes, retained robot named joint/actuator mappings. Added independent 960x540/110deg FPV Quest panel on TCP10086, follow-camera wall clipping and opt-in live upper-body references during navigation. World uses explicit 4ms implicitfast physics with 50Hz SONIC control; default adapter remains 1ms. Ten-second upper-body walking test: zero falls/warnings, final upper joint MAE0.0932rad. Sixteen focused tests passed. Actual grasp, hand-opened door and inter-house carry remain unvalidated. Details: handshake/WORLD_RU.md. Personal recordings/assets were not published.

2026-11-28 IK recovery: fixed conflicting GMR arm bounds versus sorter/physical G1 Rev1 bounds in body-only mode, and removed rejected-frame early exits that skipped Quest commands/rendering. Actual failed frame (shoulder1.1563rad versus legacy upper1.149rad) solved three times after correction. Regression test reproduces old infeasibility. Physical world was not restarted. See handshake/WORLD_RU.md, IK TARGET REJECTED section.

2026-11-28 Quest interaction update: normal SONIC planner gait restored as default; explicit CARRY toggle blends upper-body references over0.8s. Added whole-simulation PAUSE/RESUME, HMD yaw/pitch FPV and optional head-heading steering while translating in CARRY. UI: overview above a larger central1280x720 FPV, side columns of controls. Fresh launches start paused. Actual MuJoCo pause preserved qpos/qvel/ctrl/time exactly; 19 focused tests pass. Two-house CPU mode-switch/pause probe:362 control steps,7.24 simulated seconds,0falls/0warnings. Wi-Fi APK install verified; headset visual acceptance pending wearer. Details: handshake/WORLD_RU.md.

2026-11-28 pinch input follow-up: updated TinyUI device press-edge dispatch independently of previous target; distinct controller IDs; noninteractive video panels excluded from ray tests; rectangular button hit bounds and visible hover; hand pinch hysteresis plus G1Input/G1Pinch/click diagnostics. APK built and installed over Wi-Fi. Physical scene remains paused and was not restarted. Wearer has not tried the update yet; actual pinch acceptance pending. SDK diff saved in patches/quest_tinyui_pinch.patch.

2026-11-29: restored all six pipeline processes after reboot; D415 detected, FAB approximately29FPS, both Quest streams connected, performance profile restored. Added paused-menu repositioning after XR frame gap>0.5sec or head translation>0.45m, preventing a menu anchored where the headset lay during boot. APK built/installed. Native dwell regression test passed. Operator will test in the headset separately; do not request simultaneous chat replies or restart during that test.

2026-11-29: добавлен единый локальный запуск Quest + D415: `sh run.sh` (FAB, sorter, fullbody, SONIC world, два видеопотока, открытие приложения через ADB). Ctrl+C завершает всю сессию; логи сохраняются отдельно. Проверены синтаксис и зависимости через `sh run.sh --check`; полный повторный запуск не выполнялся после просьбы остановить GPU. Инструкция: handshake/RESUME_SESSION_RU.md.

2026-11-29: актуальная инструкция Quest + D415: [handshake/QUEST_TELEOP_RU.md](handshake/QUEST_TELEOP_RU.md). Описаны запуск одной командой, управление, два reset, окружения, логи и фактические ограничения.

2026-11-29: добавлен расширенный MuJoCo-квартал из MolmoSpaces и 14 CC0-моделей Grab3D: четыре разные планировки, кафе, входной зал с разными механизмами дверей, мастерская, машины и грузовой вагон. Физика механизмов и визуальное наливание проверены отдельно; открытие и захват руками робота пока не подтверждены. Инструкция: handshake/DISTRICT_RU.md.

2026-11-29: добавлена офлайн-карта Leaflet 1.9.4 с планировками из файлов сцены, подписями мест, масштабом и живой XY/yaw позицией из физики. Отдельная панель Quest справа от FPV; интерактивная страница на localhost:8766. Автопилот не добавлялся. Документация: handshake/MAP_RU.md.

2026-11-29: в отдельной ветке experiment/g1-map-autopilot подготовлен симуляционный автопилот: python-pathfinding A*, коллизионная карта MuJoCo, pure pursuit и прежняя SONIC-политика. Четыре физических сценария завершены без падений; обход машины с нулём контактов. Выбор цели мышью и нативная сборка выбора взглядом подготовлены; фактический тест в Quest отложен до завершения текущего теста пользователя. Документация: handshake/AUTOPILOT_RU.md.

## 2026-11-29: living district

Added gym/ring, dance studio, nine residents and map targets in
`experiment/g1-living-district`. Five residents are physical policy actors;
four are explicitly visual, including an idle bartender. No autonomous pouring
or acrobatics claimed. Sourced Home Gym GLB is cached with CC0 attribution/hash.

Validated MuJoCo 3.5.0, one world, RTX 3080 Ti Laptop, CUDA, seed 11, dt .004:
`python -m handshake.check_crowd --device cuda --seconds 60 --out handshake_runs/crowd/final`.
No falls/warnings; walks 22.66/22.75 m, run 48.21 m; boxing contact .456 s,
peak summed normal force 549.77 N. PPO export max error 2.51e-6 on 32 inputs.
Three separate 55 s boxing tests at .95/1.05/1.15 m had no falls/warnings.

Fixed duplicated source floor planes, NPZ decompression inside the control loop,
and scalar future-pose sampling. Dual-render 15 s smoke measured median 49.6 Hz
physics after warm-up. Unit/integration selection: 34 passed, 2 browser skips;
actual Chrome browser selection: 2 passed. Interactive wearer review is pending.
No recordings, checkpoint, generated mesh, APK or video added to Git.

Full session follow-up: verified D415 capture, IK workers, fresh map and all
three Quest TCP feeds with decoder acknowledgements. The worktree now reuses
private calibration from a local shared cache and checks it before startup.
Unrestricted FAB reduced physical update rate to ~24 Hz; fresh NORMAL-only
camera scheduling raised it to ~39 Hz with 25 FPS world views. Recording,
CARRY and POSE always retain full camera processing. Cached predictions are
never retransmitted as fresh tracking. Added scheduling regression test.

Rejected 2 Hz camera / 20 FPS view preset after ~37 Hz full-stack smoke;
retained measured ~39 Hz 5 Hz / 25 FPS configuration. Standalone ~50 Hz must
not be reported as full-stack performance. Final selected test suite:
35 passed, 2 browser skips; separate Chrome gates: 2 passed.
Video: 40 s, 1280x720, 30 FPS, all 1200 frames decoded and contact sheet
visually inspected. ffmpeg-skill CLI was unavailable with system ffprobe 4.4;
used full OpenCV decode for verification. Video rendering used imageio's FFmpeg 7.

Quest font packaging fix: the separate SDK worktree lacked the application-local
font resources. Verified missing glyphs in device logs and blank buttons in a
headset screenshot. Added a Gradle Copy task sourcing the SDK font and an APK
preflight gate; 4 packaging tests pass, run.sh --check passes. Rebuilt and
installed over USB. A second device screenshot confirms readable button labels.
Simulation process/state was preserved and paused; no world reset performed.

Autopilot goal latch fix: keep a confirmed native target until explicit
STOP / NEW GOAL; changing gaze, pause state or tooltip metadata cannot replace
it. Fixed UDP handler preassigning request_id before Autopilot.request(), which
made the latter discard every new request as a duplicate. Paused movement-mode
changes now reach the handler before goal validation. Native latch test and
actual UDP paused-planning regression pass. A separate real SONIC control-loop
run planned while paused, resumed and arrived within .101 m, with no falls;
manual override, operator-loss stop and closed-door rejection also passed.
Added optional ground-plane --spawn X Y YAW for preserving player location
across a scene restart; it does not restore objects or NPC state.

RUN navigation: added selectable 1.6/2.4/2.8 m/s manual targets (Y or menu),
raised the software command cap, enabled RUN map goals and preserved goals
across WALK/RUN switches. Autopilot caps RUN at 2.4 and brakes before corners,
walls and destination. Acceleration .8, run deceleration 1.2 m/s²; PD unchanged.
Actual speed is now available in physics telemetry and the third-person HUD.
Speed sweep: at 1.6/2.4/2.8 command, achieved mean 1.54/1.99/2.15 m/s; 3.2
was worse at 1.71, so rejected. Twenty simulated seconds per speed, seed 11,
MuJoCo 3.5.0, CUDA, one flat world; no falls/warnings. Final release speeds
at 2.4/2.8 after three seconds braking .072/.136 m/s without falling.
RUN AP sprint/car/cafe all arrived, no falls/warnings/car contacts. Sprint:
Final braking configuration: 14 m in 11.22 simulated seconds; car 28.82 s, cafe 14.22 s. See local metrics
in handshake_runs/running and the reproducible checker commands in docs.

Crowd residents keep their previous .8 m/s² braking configuration; faster
braking applies to the player. Actual paused UDP tests verify RUN selection
and speed changes preserve an active goal. Chrome goal selection passes in
both WALK and RUN. Native APK assembled with its bundled-font gate enabled.

2026-11-29 OBS: added RAM-only loopback JPEG relay, three browser layouts,
separate G1 YouTube profile and stream.sh. Auto recording/replay disabled;
no capture models or simulation started. OBS 30.2.3 loaded all scenes at
1080p30 and reported NVENC. Two isolated unit tests pass; Chrome checked
all layouts, loaded JPEG placeholders and found no JS errors or overflow.
YouTube authentication, live delivery, sound and concurrent-load FPS pending.

OBS live network follow-up: router DNS failed for YouTube; runtime Ethernet
DNS switched to 1.1.1.1. Direct 3500 and 2000 kbps still stalled. Added local
HTTP CONNECT / verified TLS tunnel, automatically launched for the configured
loopback service, and dynamic bitrate. Actual YouTube RTMP handshake passed.
OBS measured 65.23 s / 1957 frames with zero frame drops, but congestion became
nonzero and adaptation later reduced bitrate to 900 kbps. Picture detail is
therefore limited by the connection; no claim of sustained 3500 kbps quality.
Profile preservation and stale-frame tests pass. No video recording started.

Quest blank-screen diagnosis: world control thread failed with ValueError
from ReferenceBuffer.at during PoseTransition, so the supervisor terminated
all children and force-stopped Quest. Added typed ReferenceUnavailable and
preflight of full reference window endpoints before policy history/physics
advance. Incomplete input now resets buffer clock, waits and recreates the
resume transition; unrelated model errors propagate. Nine reference tests
pass, including incomplete transition recovery and error propagation.
Relaunched living district from last reported position, start paused.

Live-view follow-up: fixed third-person look-at height (constant .85m ->
actual torso xyz), reanchor HMD neutral on reconnect and explicit resume,
retain D415 image in OBS while marking stale input. Added MJPEG retries.
Vectorized ReferenceBuffer and PoseTransition preserve scalar outputs;
10-frame interpolation median 4.51 -> .40 ms, synthetic 200-frame window.
29 targeted tests passed. Ten-second live idle-WALK probe with all NPCs
was 21.3–26.5 Hz (0.43–0.53x); full realtime is NOT achieved. Parallel
policy candidate had zero paired qpos difference but CUDA 100-step timing
3.58 -> 3.63 s, so production concurrency was reverted. Native engine pool
probe did not help and was not adopted. Private diagnostic artifacts are
in handshake_runs/perf_followup. Final Quest launch is waiting for hardware: no
USB/ADB devices and no Wi-Fi response. Human FPV validation remains pending.


2026-11-30 CPU NPC expansion: added pinned H1, Go2 Robot Lab/HIMLoco,
Lite3 and Go2 backflip adapters, exact joint/actuator mapping, CPU-only
policy loading, cache provenance and map markers. H2 static exhibit only.
Five physical newcomers plus one exhibit bring NPC total to 15.
check_npcs_cpu.sh passed: four isolated walking policies, 16-second shared
scene with three consecutive physical backflips, three isolated backflips,
asset invariance tests. No physical resets between flip attempts.
38 targeted tests pass. GPU, camera, Quest and full city were not started.
Mesh sharing reduces three-G1 MJB from 270.9 to 90.9 MB, unchanged model
dimensions/masses; contact trajectory invariance tested. Decorative FK LRU
at 50 Hz and reusable reference SLERP reduce repeated CPU work.
No claim of full-city realtime: previous live rate remains 0.43..0.53x.
Hind-leg stand checkpoints not confirmed, R1 not integrated.
Reproduce: sh handshake/check_npcs_cpu.sh. Details: handshake/NPC_CPU_RU.md.


2026-11-30 NPC expansion follow-up: B2 and wheeled Go2W with pinned RL SAR
weights plus second Go2/Lite3 patrols. Full population 19 NPCs; compact 15.
Wheel positions masked in observations, velocity-target PD for wheels,
explicit foot-to-wheel joint-name mapping. Six isolated 15-second CPU
rollouts pass. Eight walkers and three backflips pass shared 60-second
floor test; warnings 0. Existing buildings/original G1s not in this test.
Shared feed-forward actors and batch inference retain independent action
and observation histories. H1 discovered to be recurrent: kept private
actor/state per robot; reset_memory() now called on reset. Paired network
gate seed 20261130, 30 frames each, max action error 6.68e-6. Vectorized PD
matches scalar controls exactly; one benchmark .152 -> .021 ms for eight
NPCs, not a city FPS measurement. Robot proximity checks vectorized and
exclude loose objects. 40 targeted tests pass, 3 browser/map tests pass.
All work CPU-only, nice15 and single threads, no GPU/render/Quest session.
Reproduce: sh handshake/check_npcs_cpu.sh; longer shared scene command in
handshake/NPC_CPU_RU.md. Full-city realtime remains unresolved.


2026-11-30 startup regression: earlier --check used the venv directly and
missed run.sh inheriting Conda base python3 without MuJoCo. run.sh now
explicitly executes prepared fab-l Python, with G1_SESSION_PYTHON override
and missing-executable diagnostic. Checked actual shell entry point for
full/compact modes from /tmp; no GPU, camera, ADB or scene launch.


2026-11-30 live lag follow-up: running full city showed 6..7 control Hz,
0.12..0.15x, crowd prepare ~103 ms, no OMP/MKL/OpenBLAS thread limits.
Set default library threads to 1 in supervisor, OpenCV capture threads 1.
NORMAL walk/run now skips FAB inference entirely while keeping D415
preview; recording, CARRY, pose mode and pose-exit transition restore it.
Stale world status fails open to inference. Camera-budget transition tests
cover avoiding a wait-for-pose deadlock. Paired changes measured live at
28..30 Hz, 0.56..0.60x, crowd prepare ~11..12 ms. Not full realtime and not
an isolated attribution of effects. Decoupled auxiliary render cadence
(default 12 fps) from FPV (25 fps), shortened Python thread switch interval.
18 targeted tests passed. Restarted only our session, preserving player XY
yaw; props/NPCs reset. Diagnostics remain ignored in handshake_runs/
perf_npc_followup. Other user's exports/workloads not stopped.

Final render/camera-transition build could not start: ADB Quest offline,
supervisor exits before children. Final cadence FPS not measured. Previous
28..30 Hz result is from the preceding thread-limit/camera-suspension build.

USB reconnect follow-up: Quest USB and Wi-Fi visible; final build launched,
player position/yaw restored, normal WALK resumed. Twelve live timing
samples saved in perf_npc_followup/after_usb_samples.json; last three
33.72, 40.30, 38.60 control Hz (0.67..0.81x), physics ~13.8 ms and crowd
~8.5 ms. All 19 NPCs retained. Full realtime remains unresolved. Session
left running for operator testing; XR image quality not human-validated.


2026-11-30 end-of-day changes, UNTESTED at operator request:
User reported frozen third person; found live local shared-memory frames
but repeated TCP10082 connect timeouts. Native ReadAll retried EAGAIN
forever for blackholed peer, preventing accept of replacement sender.
Added 2.5-second no-progress disconnect. APK build completed before user
requested no further tests; saved new local checkpoint, not installed.
Third-person render default restored 25 fps; camera inference suspension
retained for unused NORMAL mode only. Map screenshot was visibly cluttered:
permanent POI labels replaced by numbered points and 14-row sidebar;
gaze metadata now uses disjoint sidebar rectangles. Static screenshot
reviewed, not operator-validated. Hot-reload timeout now clears targets
and retries rather than terminating physical session. Earlier in this
edit an invalid page reload did terminate the running supervisor; it is
now stopped, not silently left running.
Four physical acrobat lanes with timed starts, learned flip -> learned
walk-home -> rest/repeat. No qpos resets between attempts. Fallen/blocked
actors stop. Three walking patrols replaced, preserving total19; compact
keeps15. This new skill handoff is NOT tested, and no quality claim is made.
No tests, simulation or Quest start after stop request. Save/push only.


2026-12-01 warehouse staging: inspected adjacent local ACT conversation and
training README for context only. No private/commercial geometry, data or
checkpoints copied. Open source Kenney Factory Kit 3.0, author-uploaded CC0
archive SHA256 pinned, 4.5 MB cache; seven selected models converted to MJCF
with shared palette and exact source provenance. Scene beyond dance studio,
center(-14,119), open 3m entry, 6m stationary belt, scanner, console, three
open bins, static inventory, four physical80g parcels, G1/small-arm mount
sites. No sorting robots/policies or automatic activation implemented.
Road, map and costmap extended to warehouse;15 gaze targets fit16 capacity.
CPU qualification --district passes, MuJoCo3.5.0, dt.004,num_envs1,seed0,
zero initial penetration/warnings, stable parcels and open-bin drop tests.
District compile+entry ray+planned route verified, without NPC policies.
Separate scene 8 meshes/2844 vertices/88geoms/24DOF. Three map/browser tests
and nine camera/scene/budget tests pass; 13 autopilot tests, including two
browser confirmation tests, also pass (25 total). Old tooltip selector
updated to the explicit destination sidebar. Static renders inspected; no full
Quest launch or city FPS claim. Repro: python -m handshake.check_warehouse
--district; --render for OpenGL images. Public handoff: WAREHOUSE_RU.md.


2026-12-01 three-district implementation authorized by owner (coordinates
may change). Added single metric layout with entertainment8..78,
services82..166, industry174..252. Complete fixed frames move existing
venue geometry, doors, props, signs, source warehouse sites; actors/routes
share actual coordinates. Four houses reoriented by external doorway IDs;
recessed house0 doorway faces west with yaw0, not the erroneous max-bound
normal. No costmap obstacle removed to force a route. All 15 approaches
plan successfully from hub. Small scene keeps legacy layout/bounds.
Explicit floor-only planned sites, no fake sports policies. No actor count
increase. Hierarchical Leaflet UI exports4 region selectors and current
venues,5..11 visible disjoint rectangles. Native selector IDs1000..1003
route via G1VC14->G1MD localhost15564, never navigation view11. New APK
checkpoint built and native gaze test passes; not installed/launched.
CPU qualification: MuJoCo3.5.0, dt.004,num_envs1,seed0,500steps no warnings;
frame transforms, nonoverlapping footprints and all15 routes verified.
Map/physics/controls tests run in their existing appropriate environments.
Static map and OpenGL district images inspected. Runtime Quest, full NPC
skill cycles and new city FPS remain NOT_RUN. Docs/commands in
handshake/DISTRICTS_LAYOUT_RU.md. Repro: python -m
handshake.check_district_layout. Baseline wear pipeline untouched.

Validation totals: core32 pass; autopilot11 pass/2 browser skips in fab-l,
separate map/browser suite7 pass in instanthmr, native C++ gaze executable
pass, APK assembleDebug successful. Library environments not modified.

2026-12-01 careful follow-up verification at owner request. Remote branch
unchanged at start. Fixed only a zero absolute tolerance in the small-house
attachment test: quaternion rotation residual 2.22e-16 m, allowed 1e-12 m.
No runtime geometry or controller changed. CPU fab-l suite41 pass/2 browser
skips; instanthmr map/browser7 pass; C++ gaze test pass; sh run.sh --check
passes. Repeated check_district_layout: all15 paths reachable,500 physical
steps,0 warnings,ngeom7897,seed0,MuJoCo3.5.0,dt.004,1 world,no NPC policies.
GPU/Quest/live session not started.

2026-12-01 watched remote and integrated transport specs d1ed36f/6a07ecc.
Audit reproduced unintended world reset on SONIC ready=False: actual root
(4,5) replaced by reference(90,80). compute_control now primes observation
history from current state, preserves physical arrays/time/fallen/last
action; explicit reset APIs unchanged. Regression fails before patch and
passes after, both infer=False and real CPU ONNX infer=True. Existing
controller/reset/navigation/physics suite26 pass; new2 variants pass.
Physical G1/Inspire nominal hold3s no falls/warnings. No vehicle, seating
claim, new policy download, GPU load or Quest launch. Transport doc audit
records NOT_RUN stages and lack of identified local sitting reference.

2026-12-01 user launch failed with capture No device connected after loading
FAB-L; supervisor killed whole session. Added --camera auto/off/required,
light RealSense probe before pose model startup, auto omission of capture
without device and one-time optional-capture failure warning. Required
camera and all other worker failures remain fatal. Existing Quest controls
and fullbody renderer continue running. Current arms need camera fusion,
so no Quest-only arms claim. Five focused tests pass, camera-off --check
passes. No live Quest/GPU start.

2026-12-01 owner reported empty sites, camera occlusion and illegible signs.
Clarified planned reserves remain unfinished intentionally. Camera ray mask
previously only house groups3/4, missing district group1. Added environment
ray probes at center/edges, skip hero tree without changing shared model,
exclude nonphysical sign planes group2, allow <.4m in tight spaces. Seven
world/camera tests pass incl close-wall, district wall and frame-edge cases.
Thin box texture mapping replaced with two bounded textured planes; larger
bold Russian lettering, emissive contrast. Front/back images inspected,
upright and nonmirrored. CPU check_district_layout:15 paths,500 steps,0
warnings,7916geoms. No live process/Quest restarted. Core scene/crowd/assets
suite15 tests pass. Physical policy parameters unchanged.

2026-12-01 added optional Microduck group without restarting live session.
Pinned Pollen official Space efedf47f4d4ae52d17ad2e108a5b8795d41537a3,
45 files6.8MB, model/weights/meshes hashes, separate Apache/CC-BY-NC-SA
source licensing. Two NPCs share common mjData and physical step; names
resolve joint/actuator/sensor IDs. CPU ONNX61->14, XML PD retained, no BAM
equivalence claim. Walker .15 command stood still; official .25 traverses
8.97..9.01m/min. Six60s runs (3seeds x dt.004/.005) no falls/warnings,
three squat/stand cycles/run. Actual leg/knee contact, no trunk support;
changed qualification to explicit kneeling squat, not fabricated sitting.
Shared-world3s allNPC CPU smoke no hero/duck falls or warnings. CPU-only
world p50/p95 67/334ms fails20ms; optional default0 until CUDA/Quest gate.
Isolated paired tick p95 1.19..1.95ms. Test suite21 pass, includes three
new mapping/no-state-write/reset-preservation checks; preflight with
G1_MICRODUCK=1 --camera off --check passes. Images inspected separately.
Main G1 teleoperation and current session unchanged.

2026-12-01 optional physical G1 Moves profile, no live restart. Pinned
dataset9ed267d/code85cadbe/mjlab e788f29; five chosen primary160D exports,
43 required files28MB, SHA256 and license/provenance tracked, binaries
external. Audited standalone CPU runner, source XML and ONNX metadata;
obs/action parity32 states per clip max<2.9e-7/7.2e-7. All5 clips3seeds
60s Euler dt.004 pass, 3 dance or7 karate cycles without reset; nominal
upstream5ms cycles also pass. Own shared3-actor flat scene60s passes.
NSE154 M15 drift2.58m/min versus primary160 .45m, chose privileged sim
state primary version; no hardware perception claim. Original gains,
armature, effort limits, masses/inertias preserved. Only actions->position
actuators at50Hz; scene physics remains250Hz. Tracking failure separated
from physical fall, stage bounds2.5m, no hidden recovery. Default flags0.
Common full-world3s CPU smoke with both new groups passes no warnings,
no hero/newNPC falls. CPU p50/p95 72/371ms fails20ms; CUDA/Quest NOT_RUN.
24 core/optional tests pass, three browser map tests passed earlier.
Microduck endurance3x360s passes: 12legs=3 routes,20 squat cycles, no
falls/warnings, ~53.7m walk and ~.6m sitter drift per run. Camera collision
check on7916geom scene median/p95 .46/.55ms, no whole-world FPS claim.

## 2026-12-01 LAN desktop multiplayer

- Added optional physical G1 player slots, shared SONIC sessions and independent history/nav. One existing physics owner advances every actor. No animated substitutes or root-state movement.
- Added LAN browser leases, input validation/sequence ordering, stale stop, own-robot reset, mouse/keyboard walk/run, FPV/chase JPEG and reconnect. Browser-only startup needs no Quest/D415. Normal launch defaults to zero desktop slots.
- Passed 6 new tests, 19 world/assets/reset/navigation regressions, two-context Chrome checks and finite real CPU/CUDA host checks. CPU16s rollout: first player10.91m, stationary second0.072m drift, both upright, zero warnings. Camera outputs inspected in small scene and district.
- Power-saver preserved. Small live CUDA host ~39Hz; full NPC + Quest performance gate not run. No user world/Quest restart and no training. Commands, policy hashes and limitations in handshake/DESKTOP_LAN_RU.md and local handshake_runs/desktop_lan/.

## 2026-12-01 Sports catalogue and shared Quest/desktop/NPC world

- Prepared all60 primary G1 Moves ONNX exports, SHA256-pinned,162.8MB outside Git. Full clip60/60 and three-cycle59/60 gates with seed0; B_AttackKarate stays one-shot. Four actor slots and off-thread local gallery; selection explicitly resets only selected actor.
- Added physical HUSKY robot/board adapter and28m skating arena. Three360s seeds: >=6.20 laps, radius<=13.067m, no falls/warnings, wheel drive force0. Exact10.5m circle tracking not claimed; boundary command brakes instead of moving state.
- Pinned OmniXtreme weights/model/reference. Native149s probe and common-data165s rollout pass, mean joint error0.082rad, reference height p95error0.049m. Uses original obs/action/envelope/friction code with one shared-world step, independent RNG; holds final target, explicit restart only.
- Preserved parallel NPC voice/brain edits and APK integration. Added per-desktop observer validation, own talk leases, loopback-only NPC proxy, local text/audio reply panel in LAN game. Native Quest defaults remain backward compatible. Updated existing idle NPC service to desktop-observer protocol without restarting the physical world. No new paid API calls.
-69 targeted regressions passed; sports startup --check passes. Two Chrome clients + all sports actors + mock local brain: PC1 focus and FAQ reply, PC2 cannot take lease, end closes conversation, gallery changes dancer. No NaN/warnings/failures in65.6s wall test. Heavy profile35.4s sim (~0.54RTF), performance limit documented rather than hidden by skipped physics.
- Primary sources/revisions and deferred Go2 Atomic/DribbleBot/APEX/ice work documented in handshake/SPORTS_WORLD_RU.md. Private recordings, weights, keys and runtime logs remain outside commits.

## 2026-12-01 Launch timeout and lightweight default

- Fixed USB preference and removed am-start -W: XR first-frame wait no longer aborts all physics/PC clients. Handle timeout with process probe and keep the shared session alive. Actual device log: launch blocked by Horizon OS system dialog; no blind confirmation sent.
- Sports defaults compact population and Omni disabled; --full restores previous maximum roster. All60 G1 Moves remain in gallery. LAN links surfaced in launcher terminal.
- Unoccupied avatars keep50Hz SONIC but skip unnecessary locomotion planner until joined. Three60s seeds upright/no warnings, extra seed0 displacement1.7cm. Constant-PD experiment fell and was discarded; no physics/feedback freezes shipped. Live Quest lightweight performance still to be measured.


### 2026-12-01: снижение лишней нагрузки браузерного FPV

Кэш индексов собственных визуальных геометрий головы заменяет полный обход сцены при каждом FPV-кадре. Проверяются перестановка и исчезновение геометрий; маски коллизий не меняются. Для CPU-планировщика SONIC отключено активное ожидание потоков ONNX Runtime. Частоты физики и политик сохранены. Девять unittest-проверок (scene_geom_hider, session_camera, desktop_lan, desktop_npc, npc_native) прошли. Изменения вступают в силу при следующем запуске; прирост скорости общего мира пока не измерен. Галерея 60 навыков: http://127.0.0.1:8792/ (28 танцев, 27 карате, 5 дополнительных).


### 2026-12-01: GPU-планировщик спортивного мира

`sports.sh` задаёт `G1_PLANNER_DEVICE=cuda`: общий экземпляр весов и блокировка вызовов для Quest, NPC и ПК, независимые контексты Navigation. Откат: `G1_PLANNER_DEVICE=cpu sh sports.sh`. Текущая сессия не обновляется автоматически. CPU остаётся базовым значением при прямом запуске Python.

Изолированная проверка на работающем ноутбуке: CPU-планировщик 70–115 мс после первого вызова, CUDA 21–26 мс; первый CUDA-вызов 286 мс. Три команды (режимы 0/2/3, скорости 0/0.7/1.8), random_seed=11: максимальное расхождение CPU/CUDA 3.86e-5, по 44 кадра. Это проверка трёх входов, не всех траекторий.

`G1_PLANNER_DEVICE=cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handshake.check_cuda_navigation`: один G1, 20 с, MuJoCo 3.5.0, physics_dt=.004, control_dt=.02, без возмущений. Минимальная высота корня .7455 м, предупреждений 0, состояния конечны, два клиента общего планировщика дали одинаковые результаты. Провал теста: высота <.5 м, предупреждение, неконечное состояние или расхождение параллельного запроса >1e-5. Проверяется ходьба, а не качество остановки. SHA256 планировщика 39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea. Метрики: handshake_runs/cuda_navigation/. Два теста выбора провайдера и семь тестов Navigation прошли; до этого прошли 16 проверок навигации, FPV и LAN. Прирост общей частоты полного города ещё не измерен.


### 2026-12-01: пакетные референсы и проверка выноса на .109

`LocalGestureReference.at_many` вызывает пакетный интерфейс базовой навигации один раз, затем вычисляет жесты над массивом. Скалярный путь сохранён для проверки; тесты сравнивают начало/конец жеста, пределы суставов и переключение планов. `G1 Moves` повторно использует преобразованный референс текущего кадра, не пересчитывает его для observations и termination. Состояние симуляции, политики и частоты не меняются. Новые функции требуют следующего запуска; работающий мир не перезапускался.

`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handshake.check_gesture_batch`: 600 повторов, первые 50 исключены, seed=42 для тестовых данных; десять скалярных кадров median .966 мс / p95 1.117 мс, пакет .166 / .205 мс. Это микробенчмарк, а не FPS города. Тест кэша reference сравнивает оригинальное преобразование на кадрах 0/0/1/2/0 без изменения полей мира.

Короткий cProfile (70 control steps, .004 physics_dt, компактный спортивный состав, 2 PC-аватара, без рендера и NPC-чата, CUDA): 2.279 с, внутри mj_step .979 с, Crowd.prepare .793 с. На пользовательском мире наблюдались 28.3 Гц, стадии 2.46/15.07/15.80 мс. Цель 50 Гц не достигнута.

Проверенные, но не включённые варианты:
- CPU вместо CUDA для SONIC encoder+decoder: 7.90 против .99 мс median, 55 входов seed=42; хуже.
- CUDA Graphs с фиксированным IO по [документации ORT](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#using-cuda-graphs-preview): изолированные outputs совпали, 20 с ходьбы прошли с тем же конечным состоянием (4.32 против 6.05 с wall), но короткий городской профиль занял 2.939 с против 2.279 с. Конкурирующая работа GPU и разное время замеров мешают считать это контролируемым сравнением. Производственный адаптер не оставлен.
- Временное закрепление рендера/физики на P-ядрах: 26.87 против 27.13 Гц median в двух шестисекундных окнах, прежние affinity восстановлены. Недостаточно для включения.

Сервер alpc@192.168.0.109: Ryzen 5 5500, RTX 3060, V100. ICMP median около .17 мс (5 пакетов); в .venv-remote-voice найден ORT CUDA. Планировщик проверен отдельным SSH-stdio процессом на RTX 3060: первый запрос 378 мс, последующие 23.1–24.1 мс вместе с JSON/SSH, конечные массивы 44×36, конечны. Это не подключённый production offload и не проверка численной эквивалентности remote/local. Скопированы веса и probe worker в ~/.cache/g1-policies/sonic-low-latency на сервере; процесс завершён, порты не открывались, существующие сервисы не менялись. Полная физика осталась локальной. Артефакты: handshake_runs/performance_20261201/.

Для дальнейшего достижения 50 Гц нужен отдельный проект управления физическими зонами: учёт всех наблюдателей, видимости/границ контактов, сохранение полного состояния и проверенные переходы. Простое отключение политики у невидимого динамического тела не реализовано, поскольку оно не останавливает расчёт физики и может привести к падению.


### 2026-12-01: 50 Гц на простой сцене подтверждены

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m handshake.check_simple_rate`. Один физический G1 на полу, SONIC CUDA, GPU-планировщик, physics_dt=.004 (250 Гц), управление .02 (50 Гц), без NPC/видео/сетевых клиентов. random_seed планировщика 11, без возмущений, MuJoCo 3.5.0.

Без ограничения: 10 с симуляции за 3.596 с, 139.05 управляющих шагов/с, RTF 2.781. С заданной частотой: 20 с симуляции за 20.00008 с, 49.9998 Гц, пропусков дедлайна 20 мс — 0/1000; median работы 4.47 мс, p95 10.28 мс, максимум 14.45 мс. Падений/предупреждений/ошибок планировщика нет, состояния конечны, минимальная высота корня .7386 м в paced-прогоне. Синхронный планировщик в unlimited и асинхронный в paced — это разные режимы, а не парное сравнение оптимизаций. Загрузка моделей исключена из замера. Артефакт: handshake_runs/simple_rate/metrics.json с хешем планировщика. Критерий текущего smoke: отсутствие падения, предупреждений, неконечных состояний и ошибки планировщика; deadline_misses записываются отдельно. Это подтверждает 50 Гц на простой сцене, не на полном городе с рендером.


### 2026-12-01: простой G1 с двумя видеопотоками Quest

Живой запуск через physical_live: один G1 с Inspire на полу, SONIC CUDA, GPU-планирование, physics_dt=.004, control_dt=.02; без NPC/D415. Штатные renderer и send_quest_video: третье лицо 400×720 и FPV 1280×720, оба отправлены как JPEG 1280×720 по Wi-Fi на Quest, по 25 FPS. Первые 5 с — прогрев, следующие 25 с — замер. Физика median 49.984 Гц, минимум секундных окон 49.948 Гц, падений нет. В конце окна оба потока подтверждали декодирование всех 620 отправленных кадров, скорость около 24.65 FPS. Однако XR uploads отставали, upload_age около 3.57 с, appFrames=13; визуальная плавность в надетом Quest этим замером не подтверждена. Сцену оставили работающей для проверки оператором. Это не полный городской pipeline и не камера D415.

Метрики: handshake_runs/simple_video/metrics.json, логи world/third/fpv/controls в той же папке. Воспроизведение после остановки текущего мира: `python -m handshake.check_simple_video`; нужен установленный APK, ADB-подключение и Quest 10.42.0.119. Первые 30 с задаётся ходьба .4 м/с; далее сцена остаётся запущенной до Ctrl+C. Не устанавливает APK. Файл репозитория обобщён из выполненного временного supervisor: выбор ADB serial и flock добавлены, синтаксис проверен, повторно работающая сессия ради проверки не перезапускалась.


### 2026-12-01: поэтапный замер города и NPC

[Отчёт по производительности](handshake/PERFORMANCE_LADDER_RU.md) содержит 11 конфигураций и повторы. Пол/дом/город без NPC: 50 Гц; город с 3 пешеходами и 2 боксёрами: 50 Гц. Патрули и Microduck: 47–50 Гц. Добавление 4 G1 Moves: 40.54/40.89 Гц; HUSKY: около 39 Гц; один активный ПК-аватар с серверной камерой: 34.18, два: 31.30 Гц. Во всех случаях включены два видеопотока Quest по 25 FPS, штатная физика .004 и управление .02. D415/оценка позы/диалоги отключены. ПК-клиенты синтетические с heartbeat, браузерный decode не измерялся. Ошибочные подготовительные прогоны исключены и помечены в артефактах.

Воспроизведение: `python -m handshake.check_world_stages --window 15` при остановленном мире и открытом Quest. Скрипт перезапускает отдельные диагностические сцены, не меняет production-состав NPC. Исправлено растягивание вертикального видеокадра в send_quest_video: сохранение пропорций с полями. Проверены изображение и пять тестов (video_aspect, world_stage_worker, scene_geom_hider). Тестовые процессы после серии остановлены.


### 2026-12-01: одно место ПК по умолчанию

run.sh/sports.sh/multiplayer.sh выделяют один ПК-аватар, явная переменная G1_DESKTOP_PLAYERS сохраняет приоритет (0 = только Quest). Активные инструкции обновлены. Проверены четыре shell-маршрута с подставным Python без запуска GPU: везде default=1, отдельный override=0 сохранён; shell syntax checks прошли. Пропуск инференса по видимости не включён: динамика физических NPC продолжает требовать контроллера и mj_step. Условия дальнейшей зональной оптимизации описаны в PERFORMANCE_LADDER_RU.md.


NPC focus fix (2026-12-01): read composed resident metadata from `world_info.district.residents`; the previous top-level lookup produced an empty dialogue catalog. Verified with 8 catalog/attention tests. An already running world needs restart to load this fix.


2026-12-01 — Исправлена озвучка первого NPC-приветствия в Quest: native TALK запрашивает speak_greeting, сервер возвращает WAV и generation, приложение воспроизводит его тем же плеером, что ответы. Добавлены аудиофокус, усиление тихого PCM с ограничением пика и последовательная отмена перед записью. Проверки: 23 теста, сборка APK, две реальные локальные ASR→LLM→TTS реплики на .109 без fallback; APK установлен в подключённый Quest. Пользователь уточнил: последующие реплики и ранее озвучивались, молчало только приветствие. Слышимость нового приветствия в шлеме пока не подтверждена пользователем.


### 2026-12-01: пауза изолированных спортивных площадок

[Описание зон и ограничений](handshake/ZONE_ACTIVITY_RU.md). G1_ZONE_ACTIVITY=1 по умолчанию в run.sh/multiplayer.sh (sports.sh наследует). Дальние скрытые площадки приостанавливают физику, политики и локальное время; учитываются все игроки, реальные позиции камер и внешние динамические объекты. Позиции не перезаписываются, сохранённые скорости восстанавливаются перед продолжением. Неподдерживаемая модель или неожиданное пробуждение возвращают обычную активную симуляцию. Патрули, Go2 с сальто и OmniXtreme пока не отключаются.

41 целевой тест прошёл. CPU-прогоны настоящих танцевальной политики, пары боксёров и Microduck: по 30 активных секунд, по 19 пауз, нулевой дрейф qpos во время паузы и точное восстановление скорости, без падений/предупреждений. Полный город на CPU: 14 симуляционных секунд, пробуждение площадок второй камерой, без termination/падений/предупреждений. Новая система наблюдается в текущей телеметрии, но управляемый замер FPS с Quest не выполнен: пользователь предпочёл самостоятельно перезапустить сессию. Отключение: G1_ZONE_ACTIVITY=0 sh sports.sh.


2026-12-01 — Quest: NPC TALK включает разговор с автоматическими репликами, 3 с тишины отправляют WAV; начало речи останавливает NPC и отменяет предыдущую генерацию. SEND NOW — досрочная отправка; END/пауза/фон выключают микрофон. Эхоподавление Android и сверка с PCM ответа; серверные generation fences защищают от старых ответов. 40 targeted tests и Gradle build прошли. Модели/ASR/TTS остаются на .109. Подробности и ограничения: handshake/NPC_REMOTE_VOICE_RU.md, раздел «Автоматические реплики». Акустическая проверка в Quest с человеком пока не выполнена.


### 2026-12-01: пригибания при беге и HUSKY

[Разбор и результаты](handshake/GAIT_AND_SKATE_FIX_RU.md). Выбор gait теперь соответствует диапазонам исходного SONIC: RUN от 2.5 м/с; возвращён штатный seed 1234 вместо 11. CUDA-прогоны G1 с Inspire: по 20 с на команды 2.4/2.8 м/с, минимум высоты корня после разгона .724/.700 м, без кадров ниже .65 м, падений и предупреждений. CPU-прогоны и 14 с города с NPC тоже прошли.

Восемь геометрий скейтборда теперь видны при штатной маске городского рендера; физические свойства сохранены. Центр площадки перенесён с (16,68) на (20,68), край x=6 с зазором 1.3 м от тротуара; карта и навигационные границы обновлены. На новом месте HUSKY прошёл 360 с и 6.229 круга, без падений/предупреждений, моторное усилие колёс 0. Пройдено 38 целевых тестов и 13 тестов карты/навигации; 3 дополнительные проверки пропущены окружением. Изображение доски проверено. Текущий мир не перезапускался; изменения применяются при следующем запуске.


2026-12-01 — Самоописание NPC привязано к подключённым контроллерам (`npc_identity.py`). Общая фраза «можешь только разговаривать» заменена различением навыков тела и команд через диалог. Go2-акробат знает про сальто назад/возврат/отдых; обычный Go2, Husky, G1 Moves, боксёры, бегун, Microduck, OmniXtreme и визуальные персонажи получают разные факты. Local/API используют общий контекст; FAQ тоже учитывает собственные навыки. Реальная qwen38-fable:q5 на .109 проверена пятью вопросами: акробат подтвердил сальто, отказался обещать выполнение по голосу, другой Go2 не присвоил сальто; после уточнения визуальной роли тренер верно сообщил об отсутствии физического бокса. API-контракт проверен mock без платных вызовов. 35 targeted tests passed. Сервер .109 обновлён, мир не перезапускался. Код crowd добавляет свежие mode/attempts/fallen/clip/cycles в подписанный каталог; эта новая телеметрия начнёт поступать после следующего запуска мира, до этого NPC не знает текущую фазу и не должен её придумывать.


2026-12-01 — Дополнена проверка всех авторских NPC: боксёрские роли, физические танцоры G1 Moves, визуальные танцоры, тренер, бармен, все дополнительные роботы и Go2-площадки имеют отдельные карточки. Реальная модель при первом прогоне приписала танцору сальто; поэтому явные вопросы «кто ты/что умеешь» теперь отвечаются непосредственно по карточке навыков в обоих backend, без генерации новых способностей моделью. Восемь ролей перепроверены через рабочий backend на .109; 37 targeted tests прошли, включая полный roster и отсутствие вызова модели для прямого списка навыков. Свободный диалог остаётся генеративным, ошибки в нём не исключены. Обновление развёрнуто на .109 без перезапуска мира.

### 2026-12-01: 47–50 Гц в спортивном профиле Quest

В контролируемых прогонах с двумя TCP-видеопотоками и без ПК: 47,54 Гц вдоль
улицы за 30,46 с и 49,80 Гц в спортивном квартале за 24,14 с. Падений и
предупреждений нет. HUSKY во втором прогоне активен 32,4 симуляционные секунды,
Go2 выполнил три успешных сальто. Physics dt=.004, control dt=.02, FP32-веса
сохранены. Это средние по двум сценариям, не гарантия минимальной частоты.

`sports.sh`: по умолчанию ноль ПК-слотов, предел активной симуляции NPC 40 м
и планировщик по SSH на RTX 3060 сервера .109 с локальным CUDA fallback.
Направления камер учитываются с запасом; поворот инициирует проверку пробуждения.
Северные патрули объединены; груша включена в спортзал. У H1/Go2/Lite3 и SONIC
сохраняются независимые состояния и локальные часы при паузах. Объекты дальше
40 м могут явно приостанавливаться даже в поле зрения; анимацией это не заменено.
OpenCV ограничен одним потоком, статический геометрический вид кешируется.

40 целевых тестов прошли. SONIC: 13 пауз за 20 активных секунд; H1/Go2/Lite3:
38 пауз за 30 активных секунд, без падений, с нулевым дрейфом позы и ошибкой
восстановления скорости. Проверены shell defaults/overrides. Варианты с отдельным
рендер-процессом, culling, affinity, CG/thread pool, INT8 и dt=.005 не включены
из-за отсутствия достаточного выигрыша. Подробности и артефакты:
handshake/PERFORMANCE_45HZ_RU.md. Обычная сессия перезапущена с разрешения пользователя.

Проверка обычного запуска sports.sh: 47,39 Гц за 29,29 с со всеми процессами
коллажа, карты и транспортом NPC-голоса. Все NPC и герой без падений, ошибка зон
отсутствует. Сессия 20261201-173633 оставлена работающей на паузе.


2026-12-01 — Подготовлен авторазговор по Quest focus (мир уже удерживает взгляд 1 с). Java G1GazeTalkGate делает одну попытку на встречу со взглядом, не переоткрывает после END, разрешает повтор после потери фокуса 1.5 с; разрешение микрофона по-прежнему необходимо. Новый клиент требует stop_before_talk: сервер создаёт WAITING сессию, мир применяет команды остановки через существующие контроллеры, подтверждает низкую скорость 0.4 с, только после этого `/api/greeting` озвучивает приветствие и клиент открывает микрофон. Pending можно отменить через END. Нет записи qpos/qvel, внешних сил, усыпления видимого NPC или остановки управления в воздухе. Поддержаны команды остановки SONIC пешеходов/бегуна, дополнительных пешеходов, Microduck и Go2-акробата; последний завершает полёт и не начинает новое сальто, таймеры отдыха/возврата сохраняются. У визуальных персонажей приостанавливается только воспроизведение движения. Бокс, G1 Moves, OmniXtreme и Husky не имеют здесь квалифицированного перехода в спокойный режим: новый строгий клиент явно отклоняет разговор с ними вместо речи во время продолжающегося навыка. Это оставшаяся часть запроса, а не поддержка остановки всех NPC.

54 targeted tests passed (Java gaze/turn/echo harness, signed WAITING→ready handshake, no greeting before ack, flight completion without retrigger, NPC/Quest/LAN/crowd/Microduck/Husky checks). Gradle build и скан APK на проектный ключ прошли. Backend и gateway на .109 обновлены обратно совместимо. Новый APK собран, но ещё НЕ установлен; текущий мир НЕ перезапускался, новая остановка в живой сцене НЕ проверена. Нужен согласованный перезапуск мира и установка подготовленного APK. Новое поведение не объявляется работающим в текущем старом запуске.

### 2026-12-01: голос Quest и NPC в OBS

Добавлены два независимых аудиоисточника во все сцены G1 Live. Официальный
scrcpy 5.0.1 (проверенный SHA-256), audio-only: microphone voice-communication
и playback с audio-dup. Звук остаётся в шлеме; приватные шины PulseAudio
передают его в OBS без вывода в динамики ПК и без файлов записи. Источники
автоматически поднимаются через stream.sh после явного включения настройки.
Устройства звука по умолчанию сохранены; маршрутизация выбирает PID клиента.
Приложение Quest, физика и код NPC-диалогов не менялись.

Реальная фраза пользователя зарегистрирована в OBS: исходный пик 0,0675,
−23,4 dBFS. Применены усиление +18 дБ, компрессор и limiter. Тестовый
AudioTrack на Quest прошёл до NPC-шины (пик .159, RMS .0536); отдельный тест
шины зарегистрирован измерителем OBS (.183). USB → Wi-Fi переподключение
сработало. Пять тестов прошли; повторная подготовка scrcpy при работающем
захвате также проверена. Эфир по просьбе пользователя оставлен выключенным.
Громкость усиленной речи и полноценный разговор в эфире ещё не оценивались.
Документация: handshake/OBS_AUDIO_RU.md.

Исправлен race при исчезновении sink-input во время USB/Wi-Fi переключения:
маршрутизация повторяется вместо завершения менеджера. Исправлена проверка
имени коллекции по реальному полю OBS currentSceneCollectionName; ожидание OBS
теперь явно отражается в статусе. Шесть тестов прошли. В запущенном пользователем
эфире подтверждены активная отправка и оба аудиомаршрута по Wi-Fi ADB.
