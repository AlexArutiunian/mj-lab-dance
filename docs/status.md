# Project status

2026-12-01 remote Quest voice migration: Whisper/Supertonic/LLM and NPC brain+
paired gateway run on192.168.0.109. Old laptop NPC worker/inference tunnel stopped;
only SSH byte transport and signed intent relay remain (~12MB total, no GPU).
Private app pairing excludes project key and desktop-proxy capability. New APK
installed, reverse8791 removed. Actual headset Wi-Fi HTTP200 plus18 native app
polls observed against remote gateway. Existing $0.008364434 ledger migrated,
old laptop accounting disabled for new calls; no added paid requests.81 targeted
tests, Gradle build and launcher --check pass. Human mic not auto-captured.

2026-12-01 NPC selection correction prepared: replace two-walker allowlist with
bounded authenticated scene catalog. Register authored physical/visual NPCs by
body names, excluding desktop/Quest players. Head-target visibility covers
flattened mocap actors without treating all static world bodies as NPCs.
Only previously qualified walkers receive turn/gesture references; sport
controllers remain unchanged. Quest now displays cached server rejection for8s,
named selected NPC and FPV aim marker. APK rebuilt;72 targeted tests pass.
Running world still has old two-NPC registry; deployment/restart pending.

2026-12-01 Follow-up launch/load fix: sports default now compact + Omni off,
full roster opt-in via --full. USB preferred for ADB management, nonblocking
XR launch; client timeout no longer tears down world. Actual Quest log shows
Horizon OS system-dialog gate, needs user dismissal in headset. LAN URLs
forwarded into supervisor terminal. Unoccupied desktop avatars retain50Hz
SONIC feedback, defer locomotion planner until join;3x60s idle passes, seed0
drift1.7cm. Live lightweight Quest performance not yet measured.

2026-12-01 separate GPT-Live-1.1 voice smoke PASS: synthetic Russian audio
input, recognized input and spoken Russian output transcripts,362240 bytes
PCM16/16kHz output, session.started and confirmed session.closed(close_requested),
final usage10s, estimated $0.008333334. Shared ledger total $0.008364434;
no unknown calls. HTTP403 before Upgrade on first attempt corrected by server
client without Origin. This does not implement Live in the Quest APK: current
native voice remains local STT -> local/Luna text -> local TTS. No human mic,
backend delegation, new live-app rollout or additional Quest restart.

2026-12-01 Sports + shared clients integration: all60 G1 Moves exports pinned,
60 full clips/59 three-cycle passes (seed0); four actors and explicit per-actor
reset gallery. HUSKY common adapter3x360s: six continuous laps, no falls or
warnings, passive wheels; arena enlarged28x28m. OmniXtreme native149s and
shared165s reference-aware checks pass, optional CPU/CUDA actor, no auto reset.
Conversation/native-voice work preserved from parallel chat; desktop NPC focus
and leases now separate per observer. Two actual browsers + complete sports
world + mock local brain tested: own PC conversation, no session takeover,
physical dancer selection. Finite65.6wall/35.4sim run has no warnings/new actor
failures. Maximum profile ~0.54RTF: realtime optimization still open. Real
Quest microphone/speaker test NOT_RUN. See [sports integration](../handshake/SPORTS_WORLD_RU.md).

2026-12-01 native NPC voice integration: G1Teleop now builds Java AudioRecord/
AudioTrack transport and JNI TALK/RECORD/END/brain controls inside the existing
OpenXR dashboard. Runtime mic permission only on RECORD; pause/end stop media.
Quest launcher defaults chat on for district+crowd, selects verified new APK,
sets ADB reverse8791 and reuses/starts world-aware local voice worker. Voice
failure preserves physics. Existing desktop controls preserved. 61 targeted
regression tests pass; arm64 Gradle build and APK secret/hook checks pass.
Quest hardware disconnected: real mic/playback/UI acceptance NOT_TESTED.
No live-session restart or APK installation performed.

2026-12-01 NPC conversation first stage (feature/npc-conversation): stdlib
loopback voice workbench, local LLM+Whisper+Supertonic by default, explicit
Luna text opt-in with persistent conservative reservations. One API smoke
131/36 tokens, estimated $0.0000311; platform cap NOT_VERIFIED. 41 tests pass;
Chrome fake-device microphone/playback and local TTS->ASR exercised. Optional
HMAC world IPC, head focus/LOS and SONIC turn/local arm references prepared.
15s isolated turn smoke no falls/warnings, yaw error .0126rad; common-world
1s smoke no falls/warnings. CPU timing exceeds 20ms; no realtime claim.
Quest disconnected, no native audio APK/Live sessions/neural gesture inference
or active-session integration. See [measured limits and commands](../handshake/NPC_CONVERSATION_RU.md).

2026-12-01 LAN desktop players: optional two-player browser host and shared
Quest-world integration. Shared SONIC weights, independent histories/planners,
one physics owner; own reset, stale-input stop, FPV/chase cameras. Six new
tests and 19 regressions pass; two Chrome contexts and real CPU/CUDA host
checked. Physical 16s walk/run/stop rollout: no falls/warnings, player1 travel
10.91m, stationary player2 drift0.072m. Small CUDA host ~39Hz in power-saver;
full NPC city + Quest performance NOT_RUN. Default desktop count0.
See [LAN setup and limits](../handshake/DESKTOP_LAN_RU.md).

2026-12-01 G1 Moves optional profile: two physical dancers replace only
visual dancers; third G1 performs karate. Three dance and two karate
policies prepared, primary160D exports use privileged sim state. Source
obs/action parity over32 states/clip: max<2.9e-7/7.2e-7. Fifteen Euler
60s/3seed runs pass, >=3 cycles without reset; separate implicitfast runs
and common-world3s smoke recorded. Full CPU world72/371ms p50/p95 does
not meet20ms; CUDA/Quest gates NOT_RUN. Flags default0. Main G1 unchanged.
Microduck additional3x360s:3 full routes and20 squat/stand cycles, no falls
or warnings. See [G1 Moves](../handshake/G1_MOVES_RU.md).

2026-12-01 Microduck optional NPC group: two physical robots, original
Space legs model, CPU walk/sitstand ONNX, pinned revision and SHA256.
3x60s at dt.004 and 3x60s at dt.005 pass without falls/warnings; walker
8.97..9.01m/min and three kneeling-squat/stand cycles per run. Trunk does
not contact floor: not a seated passenger skill. Shared-world all-NPC CPU
smoke3s passes finite/no warnings/hero and duck upright, but p50/p95
67/334ms does not satisfy realtime budget; no CUDA/Quest performance gate
claim. G1_MICRODUCK=0 by default. See [Microduck](../handshake/MICRODUCK_RU.md).

2026-12-01 visual fixes prepared without restarting live session. Third-person
camera now covers district group1 walls as well as house proxies, probes
frame edges, ignores the hero subtree and decorative group2 signs, and
can shorten below the old 0.4m limit. Seven camera/world tests pass. Labels
use two textured planes instead of a thin box face, larger bold Cyrillic
text and emissive contrast; both sides inspected in isolated images.
CPU district qualification: 15 reachable routes, 500 steps, zero warnings,
7916 geoms. Live Quest visual acceptance pending next user restart.

2026-12-01 camera-optional launcher: auto probes RealSense before starting
FAB-L. No device means navigation/NPC session without capture; off bypasses
probe, required fails explicitly before Quest launch. Auto capture failure
warns once instead of terminating the world. Other worker failures remain
fatal. Five supervisor/probe tests pass; camera-off --check passes. Current
full-body/arm reference fusion still requires camera; Quest-only retargeting
is not implemented. Live XR launch NOT_RUN.

2026-12-01 transport preparation: incoming specification audited. SONIC
rearming now primes feedback from the current state without resetting the
world. Regression reproduced an unintended reference-position teleport
before the fix. Two CPU ONNX/hold variants preserve qpos/qvel, time, world
forces, last command in hold mode, fingers and fall state. 26 existing
controller/reset/navigation/physics tests also pass, including a 3 s G1
hold. Seating reference selection, seat contacts, vehicle and Quest remain
NOT_RUN. Default backend unchanged. See [transport](../handshake/TRANSPORT_DEVELOPMENT_RU.md).

2026-12-01 three-district layout: entertainment south, services center,
industry north. Complete venue frames, house orientations, objects, NPC
starts/routes, map and approaches moved together. Reserved sites explicitly
marked planned. CPU geometry/no-overlap checks and all 15 planned routes pass,
zero warnings in a short scene rollout without NPC policies. Map uses
district->venue selection; gaze browsing never issues a navigation goal.
New APK built, C++ gaze test passes. XR-on-head, walking all routes and
full-world FPS remain NOT_RUN. See [layout](../handshake/DISTRICTS_LAYOUT_RU.md).

2026-12-01 warehouse: added open Kenney Factory Kit CC0 warehouse north of
the dance studio. Stationary 6 m belt, open receiving bins, four physical
parcels, reserved G1 and small-arm work cells. No commercial sorter assets
or private checkpoints copied; no sorting policy loaded. CPU qualification
passes initial overlap, resting parcels and bin drop checks. District
compile/entrance and planned route verified; 15 map targets, disjoint rows.
25 targeted/browser tests pass. Static renders inspected, no live Quest or
full-city FPS validation. See [warehouse handoff](../handshake/WAREHOUSE_RU.md).

2026-11-30 end-of-day, UNTESTED latest changes: four Go2 acrobat lanes with
a flip/walk-home/rest cycle replace three patrols (full total remains 19).
Map destination sidebar replaces overlapping permanent labels; gaze uses
sidebar rows. Native TCP peer idle timeout added, APK built but not installed.
Auxiliary third-person render restored to 25 fps. Map hot-reload failure
should no longer kill physics. No tests/simulation/Quest launches after the
explicit stop request. Session stopped; validation deferred to tomorrow.
Details: [next-run notes](../handshake/NPC_CPU_RU.md).

2026-11-30 live performance regression: original full-city run measured
6..7 control Hz, crowd update ~103 ms. Single-thread library pools plus
unused-camera suspension improved a live probe to 28..30 Hz, crowd 11..12 ms.
Full realtime remains unresolved (0.56..0.60x). NORMAL locomotion now skips
FAB inference while retaining live D415 preview; pose-exit, CARRY and recording
restore it. Independent FPV/auxiliary schedules: 25/12 fps. 18 targeted tests
pass. Existing external user processes were left running.

2026-11-30 launcher fix: run.sh now selects the prepared fab-l Python
instead of inheriting Conda base python3, which lacks MuJoCo. Override
with G1_SESSION_PYTHON. Both full/compact shell preflights checked without GPU.

2026-11-30 NPC follow-up: added physical B2 and Go2W plus two more walking
patrols, total 19 NPCs (14 physical, 5 decorative). Optional compact mode
keeps 15. Six distinct walking policies passed 15-second CPU rollouts;
eight walking NPCs plus three backflips passed 60 seconds in a shared
small scene. No CUDA initialized. Shared feed-forward weights/batches,
independent recurrent H1 actors with memory reset, vectorized PD and
proximity checks. PD commands match scalar results; network action error
at most 6.68e-6 in the paired gate. 40 targeted tests and 3 map/browser tests
pass. Full district/Quest FPS remains unmeasured. Reproduction:
[CPU NPC notes](../handshake/NPC_CPU_RU.md).

2026-11-30: CPU-only expansion adds H1, two Go2 walking policies, Lite3 and
a physical Go2 backflip actor; H2 is a static exhibit. Four walking actors
and three consecutive backflips passed a 16-second shared small-scene test,
with zero MuJoCo warnings and no CUDA initialization. 38 targeted tests pass.
Full-city FPS and Quest presentation remain untested; GPU was left free.
Mesh deduplication and bounded decorative FK cache added. Hind-leg standing
and R1 are not implemented. See [reproduction and sources](../handshake/NPC_CPU_RU.md).

2026-11-29 live-view follow-up: third-person camera follows torso height,
FPV neutral reanchors on head reconnect/resume, OBS camera holds the last
frame with a stale label. Vectorized reference interpolation passes paired
checks; 29 targeted tests pass. Measured pre-update world rate was 0.43–0.53x;
full realtime remains unresolved. CPU concurrency improved a short probe,
but CUDA did not, so concurrency was rejected. Headset validation pending
because Quest disappeared from USB and Wi-Fi. See [notes](../handshake/LIVE_VIEW_FIXES_RU.md).

2026-11-29 Quest blank-screen fix: incomplete live reference during a pose
transition previously killed physics and therefore the whole supervised
session. Added full-window preflight and waiting/resume behavior. Nine
reference tests pass; latest living-district session restarted paused.

2026-11-29 streaming follow-up: direct YouTube RTMPS had DNS failures and
connection stalls. Added loopback RTMP to verified TLS through the existing
local HTTP CONNECT proxy, plus 720p30 and dynamic bitrate. Live OBS measured
65.23 s / 1957 frames with zero network, render and encode drops; congestion
was nonzero and bitrate adaptation continued. This is not a bandwidth guarantee.
Local recording remains off. See [OBS notes](../handshake/OBS_RU.md).

2026-11-29: added isolated OBS profile and three browser scenes via `sh stream.sh`.
OBS loaded 1080p30 and NVENC; browser layouts and synthetic RGB/stale-source
checks passed. Simulation remains stopped. Live YouTube delivery, audio and
combined simulation/OBS performance are unverified. See [setup](../handshake/OBS_RU.md).

2026-11-28 two-recording audit: prepared a separate stabilized retargeting
candidate, checked 1296 paired frames and compared against the running algorithm.
Arm fluctuation proxy decreased 19–33%, leg proxy 30–46%. Upper-arm/torso
penetrations decreased but remain nonzero. The running process was not changed;
live human validation and systematic torso-orientation correction remain pending.
See [comparison and methods](../handshake/RETARGET_REVIEW_RU.md).

2026-11-28 full-body follow-up: composed camera legs and all three waist joints
with sorter arm IK and stock five-finger Inspire DexPilot. The 121-frame local
recording has finite coordinates and no joint-limit violations. Independent
0.2 rad waist-axis tests pass. Current arm-only capture was left running;
live human validation of the separate full-body mode is pending.
See [full-body notes](../handshake/FULL_BODY_RU.md).

2026-11-28, handshake branch: added simulation-only arm retargeting through the
existing sorter Pinocchio/CasADi IK. The recorded 19..27 s Quest/camera segment
was rendered against RGB; coordinate and wrist-axis regressions pass. Local
UDP input/output smoke passed 30/30 commands. Live human tracking after this
change remains unverified. See [details](../handshake/SORTER_IK_RU.md).

Updated: 2026-08-26.

## Confirmed

- Correct deploy action is `RB + Y`.
- Correct motion is `dance1_subject2_16s_faststart.npz`, duration 16.24 s.
- Correct policy is the ONNX file from the same `dance1_subject2_16s_faststart` directory.
- The short clip is a numerically equivalent recut of full `dance1_subject2` starting at 20.50 s. Export rounding is bounded at about `1e-4 rad` in joint position and `0.003 rad/s` in joint velocity.
- A single healthy MJWarp world completes both the short clip and the full motion in existing probes.
- The floor-level fall detector uses pelvis, torso and a 0.50 s hold.
- Health/torque state can be rendered in diagnostic videos.
- Joint load telemetry and actuator derating are now aligned through MuJoCo
  `actuator_trnid`; joint-list position is never treated as an actuator ID.

## Invalidated

All survival/failure percentages obtained from large `nworld` runs before the simulator baseline issue is fixed are invalid for scientific claims. This includes healthy falls near 28–29 s in the full motion and 8–9 s in the short clip.

The timing match is expected because:

```text
20.50 + 8.00 = 28.50 s
20.50 + 9.00 = 29.50 s
```

The full-motion and short-clip incidents are the same motion segment.

## Current blockers

MJWarp worlds initialized with identical policy, motion and no randomization diverge in large batches. A 64-world local-origin control reached a maximum state spread of 4.37 and produced 10 healthy falls. This remains true after removing the XY origin grid, so coordinate placement is not the root cause.

Artificial reset perturbations are not yet a validated Monte Carlo distribution.
Even `2 mm`, `0.5 deg` and `0.002 rad` perturbations can make the healthy policy
fall around short-clip 8.3--8.6 s. These runs measure simulator/policy robustness,
not wear, and are rejected by the healthy-control quality gate.

Channel isolation with seed 1 showed that `2 mm` XY alone, `0.5 deg` yaw alone
and `0.002 rad` joint jitter alone each completed. The failure appears only for
some combined offsets, so it is a nonlinear policy robustness boundary rather
than one broken reset field. Primary wear runs now use the explicit
`deploy_exact` protocol; combined perturbations are labeled `stress_jitter`.

An early `deploy_exact` gate completed five independent MJWarp processes with
healthy `5/5`. This was only a smoke test and was not sufficient: subsequent
larger gates found healthy failures. The active incident and attempted fixes are
documented in `docs/mjwarp_healthy_fall_investigation.md`.

## Qualified healthy reference

The primary one-robot deploy reference is now native MuJoCo using Unitree's
`scene_g1.xml`, the exact deploy ONNX and the observation/control equations in
`State_Mimic.cpp` and `deploy.yaml`. A 100-process gate completed `100/100`
dances with zero falls. Every process produced:

```text
minimum pelvis height: 0.492385 m
minimum torso height:  0.784822 m
final root height:     0.758102 m
```

Three traced full runs were bit-identical across observations, actions, qpos,
qvel, controls and contact counts. Native execution reached roughly `5x` real
time headless and supports smooth realtime viewing.

Native conditional right-knee capability points produced:

```text
scale 1.0: completed
scale 0.8: completed
scale 0.5: completed
scale 0.3: floor-level fall at 3.74 s
```

These points validate simulator sensitivity only. The mapping from repetitions
to torque scale remains uncalibrated.

## Legacy CPU MJWarp reference

The CPU MJWarp physics + ONNX `CPUExecutionProvider` path passed 100 fresh
processes with seeds 1--100: `100/100` successful, `0` floor-level falls, all
trials valid. Every run produced identical extrema, including minimum pelvis
height `0.410171 m` and minimum torso height `0.702344 m`. Wall time with eight
CPU workers was 2070.27 s. The summary SHA-256 is
`03e166095b0c5cf97e90466c5178d072daea267ba502b17c0d4e5c506f16e414`.

This CPU MJWarp result remains a useful cross-check, but native MuJoCo is the
primary deploy reference because it follows the Unitree simulation-deployment
path and runs fast enough for realtime one-robot playback.

GPU MJWarp remains unqualified. Same-seed paired traces first differ in qpos at
control step 44--50 depending on the repeat and later show different contacts
and constraints. CG did not eliminate the divergence and PGS is unsupported in
MJWarp 3.5.0.

Corrected CPU conditional checkpoints on seed 1 then produced:

```text
R=0:       scale 1.0000, completed
R=100k:    right-knee scale 0.9159, completed
R=500k:    right-knee scale 0.6085, completed
R=1M:      right-knee scale 0.3000, floor-level fall at 2.90 s
```

This is a deterministic sensitivity curve under an uncalibrated wear law, not
a physical lifetime or survival probability.

## Next work

1. Finish a validated single-world experiment runner with repeatable seeds and provenance.
2. Recompute the load profile from the exact 16.24 s deploy clip.
3. Separate simulator validation from wear-model calibration.
4. Replace the scalar accelerated proxy with a parameterized multi-channel model.
5. Add real-robot telemetry schema for current, torque, temperature and faults.
6. Run paired healthy/worn Monte Carlo jobs as independent processes.

## Corrected conditional checkpoint run

An audit found that earlier scripts applied joint-ordered torque scales directly
to actuator indices. MJLab's joint and actuator orders differ; for example the
right knee is joint-list index 9 but MuJoCo actuator 18. Earlier worn outcomes
are therefore superseded. Load telemetry itself was in joint order and the
right-knee load ranking remains valid.

After mapping through `actuator_trnid`, single-world exact-start `RB+Y`
checkpoints produced:

```text
R=0:       right-knee scale 1.0000, fall 0/1
R=100k:    right-knee scale 0.9159, fall 0/1
R=500k:    right-knee scale 0.6085, fall 0/1
R=1M:      right-knee scale 0.3000, fall 1/1 at 2.76 s
```

An exact-start dose check gave:

```text
right-knee target scale 0.8: completed
right-knee target scale 0.5: completed
right-knee target scale 0.3: floor-level fall at 2.76 s
```

These are deterministic simulator sensitivity points, not survival
probabilities. The mapping from `1M` to `scale=0.3` is still an uncalibrated
model assumption and must not be described as measured physical lifetime.

## Native conditional 100-member health ensemble

The deterministic reference gate and the worn-population sensitivity test are
separate experiments. The first has 100 exact copies of the healthy model;
they are required to agree and completed `100/100`. The second keeps that
exact start, policy, motion and native-MuJoCo physics, but samples one
accelerated wear-rate multiplier per virtual robot from
`LogNormal(mean=1.0, CV=0.25)`. It therefore represents uncertainty in the
uncalibrated wear model, not a measured G1 fleet failure rate.

The completed native run (`seed=20260826`, 100 virtual robots per checkpoint,
16.24 s `RB+Y` dance) produced:

| Completed dances | Completed / 100 | Falls / 100 | Median weakest-joint health | Median weakest torque scale | Median joint-position RMS | Median pelvis RMS | Median torso orientation RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 100 | 0 | 1.000 | 1.000 | 0.000 rad | 0.000 m | 0.000 deg |
| 100k | 100 | 0 | 0.938 | 0.918 | 0.009 rad | 0.022 m | 0.818 deg |
| 500k | 99 | 1 | 0.683 | 0.608 | 0.020 rad | 0.040 m | 1.380 deg |
| 1M | 31 | 69 | 0.393 | 0.322 | 0.255 rad | 0.628 m | 57.965 deg |

The full p05/p50/p95 metrics and every trace are written under
`mvp_mujoco/outputs/rb_y_16s/native_health_ensemble_100/`. This supports the
claimed qualitative conclusion: under this assumed damage law, increasing wear
first increases trajectory tracking error and only later produces floor-level
falls. It does **not** establish when a physical G1 reaches those checkpoints.

## Dense transition sweep: 500k--1M

A denser native-MuJoCo conditional sweep used 100 virtual robots at every
`50k`-dance checkpoint. It reused each virtual robot's same wear-rate
multiplier across all checkpoints (`common_random_numbers=true`), keeping the
initial state, policy, motion and physics exact. This avoids mistaking a new
parameter sample for a change due to wear.

| Completed dances | Floor falls / 100 |
| ---: | ---: |
| 500k | 1 |
| 550k | 3 |
| 600k | 3 |
| 650k | 12 |
| 700k | 18 |
| 750k | 26 |
| 800k | 37 |
| 850k | 47 |
| 900k | 59 |
| 950k | 64 |
| 1M | 71 |

The aggregate conditional fall curve is a broad transition rather than a
single discontinuity. Its 50% crossing lies between `850k` and `900k`; the
steepest observed aggregate increment is `+12/100` over that interval. PNG,
PDF, Wilson intervals and all source traces are in
`mvp_mujoco/outputs/rb_y_16s/native_health_transition_500k_1m/`.

Individual closed-loop outcomes are not strictly monotone: there were 82
adjacent `completed -> fall` switches and 12 `fall -> completed` switches.
Thus an individual first fall is not an irreversible-damage threshold in this
model. The appropriate reported result is the aggregate conditional fall
fraction with its uncertainty interval, not a claimed physical bifurcation or
real-G1 lifetime limit.
Adaptive live timing (2026-11-28): live logs revealed frequent fixed-buffer
underruns: reference age median 149.7 ms / p95 193.7 ms, median physical rate
~11 Hz, despite the earlier 50 Hz zero-lag test. Added a causal reference clock
that increases delay when needed, keeps physics running on buffered targets,
never reverses time and catches up gradually. Target minimum is 250 ms,
not a claim of actual 250 ms end-to-end latency. Hot G1DL update command added.
Nine tests pass. Delayed UDP test (150 +/-20 ms input lag): steady physical
rate ~50 Hz, no fall; actual reference delay ~335..368 ms after warmup.
Worker/dashboard updated while capture/recording stayed running. Quest currently
unreachable; operator validation pending. See handshake/ADAPTIVE_DELAY_RU.md.

SONIC replacement (2026-11-28): downloaded official Low Latency ONNX pair and
matched its G1 observation order, joint maps, Rev1.0 robot and rotor armature.
Activated SONIC in the Quest physics view; ProtoMotions remains an option.
Physics runs in its own thread and publishes qpos copies to separate render data.
Same-reference full-interval checks: joint MAE Proto 0.1633/0.2274 vs SONIC
0.1037/0.1393 rad. Both 0/2 falls, SONIC final drift 0.088/3.487 m. TWIST2
20k fell on both clips in the experimental host and was not activated.
Native Quest stb JPEG now NEON + O3: measured 29.1..29.5 acknowledged FPS.
Added checker floor, sky and origin markers. Six tests pass. SONIC realtime
recorded UDP test measured ~50 Hz physics and 12.7 ms CPU inference; live
operator performance remains pending. Details: handshake/CONTROLLER_COMPARISON_RU.md.

General live tracking (2026-11-28): added physical_live.py, timestamped UDP
reference from fullbody_live, a 300 ms non-extrapolating future-reference buffer,
CPU ONNX at 50 Hz simulation control, effort limits, explicit fall/reset and
tracking-loss states. Quest view 2 now shows measured physics; V2/RESET forwarded.
Five buffer/control tests pass; 50-step direct smoke and a 300-packet realtime
recorded test completed (283 physical steps, median ONNX 2.02 ms). Video ACKs
confirm transport at 18..21 FPS. Active live human tracking was unavailable at
the check, so one-leg behaviour remains untested. Single-clip PPO on the server
was intentionally stopped; its weights are not used. See handshake/LIVE_PHYSICS_RU.md.

Physical tracking runs (2026-11-28): ran ProtoMotions ONNX on two local recorded
clips with MuJoCo 3.5.0, 1 ms physics, 20 ms control, explicit effort limits.
Neither clip met the sustained fall criterion, but significant root drift and
tracking error remain. Record1 8 s drift: 2.59 m; joint MAE 0.159 rad.
Comparison video: /home/al/Videos/quest_g1_physical_tracking.mp4.
Launched isolated server experiment via handshake/run_recorded_tracking_server.sh
under /mnt/data/home/arutiunyan_ag/quest_physical_tracking_20261128:
conversion, 2-iteration smoke, then 5000-iteration PPO on 512 environments,
GPU 1. Smoke passed after correcting GPU-list CLI syntax and switching the
logger to local TensorBoard. Main PPO confirmed at iteration 8/5000, GPU1
975 MiB, 41 C; initial ETA approximately two hours. Training quality is pending.

Physical tracking assessment (2026-11-28): inspected local BeyondMimic inputs
and two retargeted recordings. Irregular timestamps and nearly anchored root
need preparation before dynamic tracking. Identified ProtoMotions G1 general
tracker with ONNX and official MuJoCo runner as an untested candidate; its
future reference horizon reaches 160 ms. See handshake/PHYSICAL_TRACKING_RU.md.

FAB-L acceleration (2026-11-28): fixed ONNX preprocessing and built TensorRT 11.4
BF16 engine. Measured 40.97 ms median / 24.41 FPS on 40 recorded frames, versus
115.6 ms compiled and 286.8 ms eager on RTX 3080 Ti Laptop. All 40 detected.
Matched 20-frame comparison: mean absolute keypoint component change 2.50 mm,
max 15.19 mm. Not end-to-end VR FPS. Live capture remains off as requested.
See `handshake/FAB_L_RU.md` for commands, numerical checks and scope.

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

2026-11-29: актуальная инструкция Quest + D415: [handshake/QUEST_TELEOP_RU.md](../handshake/QUEST_TELEOP_RU.md). Описаны запуск одной командой, управление, два reset, окружения, логи и фактические ограничения.

2026-11-29: добавлен расширенный MuJoCo-квартал из MolmoSpaces и 14 CC0-моделей Grab3D: четыре разные планировки, кафе, входной зал с разными механизмами дверей, мастерская, машины и грузовой вагон. Физика механизмов и визуальное наливание проверены отдельно; открытие и захват руками робота пока не подтверждены. Инструкция: handshake/DISTRICT_RU.md.

2026-11-29: добавлена офлайн-карта Leaflet 1.9.4 с планировками из файлов сцены, подписями мест, масштабом и живой XY/yaw позицией из физики. Отдельная панель Quest справа от FPV; интерактивная страница на localhost:8766. Автопилот не добавлялся. Документация: handshake/MAP_RU.md.

2026-11-29: в отдельной ветке experiment/g1-map-autopilot подготовлен симуляционный автопилот: python-pathfinding A*, коллизионная карта MuJoCo, pure pursuit и прежняя SONIC-политика. Четыре физических сценария завершены без падений; обход машины с нулём контактов. Выбор цели мышью и нативная сборка выбора взглядом подготовлены; фактический тест в Quest отложен до завершения текущего теста пользователя. Документация: handshake/AUTOPILOT_RU.md.

2026-11-29: added a separate living district branch with three closed-loop SONIC
residents, two local PPO boxing actors in shared physics, four visual residents,
a gym and dance studio. The final 60 s single-world CUDA check had no falls or
MuJoCo warnings. Standalone dual-view interactive smoke reached median 49.6 Hz
after warm-up. Full Quest wearer validation remains pending. See
[launch, exact scope and measurements](../handshake/LIVING_DISTRICT_RU.md).

2026-11-29: fixed missing Quest menu text by bundling the SDK font at APK build
time and checking its glyph table/texture before installation. All four APK
packaging gates pass; device screenshot confirms labels after the update.

2026-11-29: fixed sticky Quest map goals and the UDP request-id ordering that
prevented goals from reaching the planner. Native dwell regression and actual
paused UDP-handler test pass. A real SONIC loop planned while paused, resumed
and arrived with .101 m final error, without falling. Live deployment of this
server change requires a physics restart; --spawn can retain player XY/yaw
but does not restore objects or NPC states.

2026-11-29: RUN autopilot and selectable manual running speeds are implemented.
Flat-ground speed sweep and three finite physical RUN routes passed without
falls/warnings; highest useful tested command is 2.8 m/s, achieved ~2.15 m/s.
See [controls, software limits and measurements](../handshake/AUTOPILOT_RU.md#бег-и-выбор-скорости).

After USB reconnect, final render-cadence build launched successfully.
Late live samples: 33.7..40.3 control Hz (0.67..0.81x). Full realtime is
still not reached. Session left running with all 19 NPCs.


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

[Отчёт по производительности](../handshake/PERFORMANCE_LADDER_RU.md) содержит 11 конфигураций и повторы. Пол/дом/город без NPC: 50 Гц; город с 3 пешеходами и 2 боксёрами: 50 Гц. Патрули и Microduck: 47–50 Гц. Добавление 4 G1 Moves: 40.54/40.89 Гц; HUSKY: около 39 Гц; один активный ПК-аватар с серверной камерой: 34.18, два: 31.30 Гц. Во всех случаях включены два видеопотока Quest по 25 FPS, штатная физика .004 и управление .02. D415/оценка позы/диалоги отключены. ПК-клиенты синтетические с heartbeat, браузерный decode не измерялся. Ошибочные подготовительные прогоны исключены и помечены в артефактах.

Воспроизведение: `python -m handshake.check_world_stages --window 15` при остановленном мире и открытом Quest. Скрипт перезапускает отдельные диагностические сцены, не меняет production-состав NPC. Исправлено растягивание вертикального видеокадра в send_quest_video: сохранение пропорций с полями. Проверены изображение и пять тестов (video_aspect, world_stage_worker, scene_geom_hider). Тестовые процессы после серии остановлены.


### 2026-12-01: одно место ПК по умолчанию

run.sh/sports.sh/multiplayer.sh выделяют один ПК-аватар, явная переменная G1_DESKTOP_PLAYERS сохраняет приоритет (0 = только Quest). Активные инструкции обновлены. Проверены четыре shell-маршрута с подставным Python без запуска GPU: везде default=1, отдельный override=0 сохранён; shell syntax checks прошли. Пропуск инференса по видимости не включён: динамика физических NPC продолжает требовать контроллера и mj_step. Условия дальнейшей зональной оптимизации описаны в PERFORMANCE_LADDER_RU.md.


NPC focus fix (2026-12-01): read composed resident metadata from `world_info.district.residents`; the previous top-level lookup produced an empty dialogue catalog. Verified with 8 catalog/attention tests. An already running world needs restart to load this fix.


2026-12-01 — Исправлена озвучка первого NPC-приветствия в Quest: native TALK запрашивает speak_greeting, сервер возвращает WAV и generation, приложение воспроизводит его тем же плеером, что ответы. Добавлены аудиофокус, усиление тихого PCM с ограничением пика и последовательная отмена перед записью. Проверки: 23 теста, сборка APK, две реальные локальные ASR→LLM→TTS реплики на .109 без fallback; APK установлен в подключённый Quest. Пользователь уточнил: последующие реплики и ранее озвучивались, молчало только приветствие. Слышимость нового приветствия в шлеме пока не подтверждена пользователем.


### 2026-12-01: пауза изолированных спортивных площадок

[Описание зон и ограничений](../handshake/ZONE_ACTIVITY_RU.md). G1_ZONE_ACTIVITY=1 по умолчанию в run.sh/multiplayer.sh (sports.sh наследует). Дальние скрытые площадки приостанавливают физику, политики и локальное время; учитываются все игроки, реальные позиции камер и внешние динамические объекты. Позиции не перезаписываются, сохранённые скорости восстанавливаются перед продолжением. Неподдерживаемая модель или неожиданное пробуждение возвращают обычную активную симуляцию. Патрули, Go2 с сальто и OmniXtreme пока не отключаются.

41 целевой тест прошёл. CPU-прогоны настоящих танцевальной политики, пары боксёров и Microduck: по 30 активных секунд, по 19 пауз, нулевой дрейф qpos во время паузы и точное восстановление скорости, без падений/предупреждений. Полный город на CPU: 14 симуляционных секунд, пробуждение площадок второй камерой, без termination/падений/предупреждений. Новая система наблюдается в текущей телеметрии, но управляемый замер FPS с Quest не выполнен: пользователь предпочёл самостоятельно перезапустить сессию. Отключение: G1_ZONE_ACTIVITY=0 sh sports.sh.


2026-12-01 — Quest: NPC TALK включает разговор с автоматическими репликами, 3 с тишины отправляют WAV; начало речи останавливает NPC и отменяет предыдущую генерацию. SEND NOW — досрочная отправка; END/пауза/фон выключают микрофон. Эхоподавление Android и сверка с PCM ответа; серверные generation fences защищают от старых ответов. 40 targeted tests и Gradle build прошли. Модели/ASR/TTS остаются на .109. Подробности и ограничения: handshake/NPC_REMOTE_VOICE_RU.md, раздел «Автоматические реплики». Акустическая проверка в Quest с человеком пока не выполнена.


### 2026-12-01: пригибания при беге и HUSKY

[Разбор и результаты](../handshake/GAIT_AND_SKATE_FIX_RU.md). Выбор gait теперь соответствует диапазонам исходного SONIC: RUN от 2.5 м/с; возвращён штатный seed 1234 вместо 11. CUDA-прогоны G1 с Inspire: по 20 с на команды 2.4/2.8 м/с, минимум высоты корня после разгона .724/.700 м, без кадров ниже .65 м, падений и предупреждений. CPU-прогоны и 14 с города с NPC тоже прошли.

Восемь геометрий скейтборда теперь видны при штатной маске городского рендера; физические свойства сохранены. Центр площадки перенесён с (16,68) на (20,68), край x=6 с зазором 1.3 м от тротуара; карта и навигационные границы обновлены. На новом месте HUSKY прошёл 360 с и 6.229 круга, без падений/предупреждений, моторное усилие колёс 0. Пройдено 38 целевых тестов и 13 тестов карты/навигации; 3 дополнительные проверки пропущены окружением. Изображение доски проверено. Текущий мир не перезапускался; изменения применяются при следующем запуске.


2026-12-01 — Самоописание NPC привязано к подключённым контроллерам (`npc_identity.py`). Общая фраза «можешь только разговаривать» заменена различением навыков тела и команд через диалог. Go2-акробат знает про сальто назад/возврат/отдых; обычный Go2, Husky, G1 Moves, боксёры, бегун, Microduck, OmniXtreme и визуальные персонажи получают разные факты. Local/API используют общий контекст; FAQ тоже учитывает собственные навыки. Реальная qwen38-fable:q5 на .109 проверена пятью вопросами: акробат подтвердил сальто, отказался обещать выполнение по голосу, другой Go2 не присвоил сальто; после уточнения визуальной роли тренер верно сообщил об отсутствии физического бокса. API-контракт проверен mock без платных вызовов. 35 targeted tests passed. Сервер .109 обновлён, мир не перезапускался. Код crowd добавляет свежие mode/attempts/fallen/clip/cycles в подписанный каталог; эта новая телеметрия начнёт поступать после следующего запуска мира, до этого NPC не знает текущую фазу и не должен её придумывать.


2026-12-01 — Дополнена проверка всех авторских NPC: боксёрские роли, физические танцоры G1 Moves, визуальные танцоры, тренер, бармен, все дополнительные роботы и Go2-площадки имеют отдельные карточки. Реальная модель при первом прогоне приписала танцору сальто; поэтому явные вопросы «кто ты/что умеешь» теперь отвечаются непосредственно по карточке навыков в обоих backend, без генерации новых способностей моделью. Восемь ролей перепроверены через рабочий backend на .109; 37 targeted tests прошли, включая полный roster и отсутствие вызова модели для прямого списка навыков. Свободный диалог остаётся генеративным, ошибки в нём не исключены. Обновление развёрнуто на .109 без перезапуска мира.


2026-12-01 — Подготовлен авторазговор по Quest focus (мир уже удерживает взгляд 1 с). Java G1GazeTalkGate делает одну попытку на встречу со взглядом, не переоткрывает после END, разрешает повтор после потери фокуса 1.5 с; разрешение микрофона по-прежнему необходимо. Новый клиент требует stop_before_talk: сервер создаёт WAITING сессию, мир применяет команды остановки через существующие контроллеры, подтверждает низкую скорость 0.4 с, только после этого `/api/greeting` озвучивает приветствие и клиент открывает микрофон. Pending можно отменить через END. Нет записи qpos/qvel, внешних сил, усыпления видимого NPC или остановки управления в воздухе. Поддержаны команды остановки SONIC пешеходов/бегуна, дополнительных пешеходов, Microduck и Go2-акробата; последний завершает полёт и не начинает новое сальто, таймеры отдыха/возврата сохраняются. У визуальных персонажей приостанавливается только воспроизведение движения. Бокс, G1 Moves, OmniXtreme и Husky не имеют здесь квалифицированного перехода в спокойный режим: новый строгий клиент явно отклоняет разговор с ними вместо речи во время продолжающегося навыка. Это оставшаяся часть запроса, а не поддержка остановки всех NPC.

54 targeted tests passed (Java gaze/turn/echo harness, signed WAITING→ready handshake, no greeting before ack, flight completion without retrigger, NPC/Quest/LAN/crowd/Microduck/Husky checks). Gradle build и скан APK на проектный ключ прошли. Backend и gateway на .109 обновлены обратно совместимо. Новый APK собран, но ещё НЕ установлен; текущий мир НЕ перезапускался, новая остановка в живой сцене НЕ проверена. Нужен согласованный перезапуск мира и установка подготовленного APK. Новое поведение не объявляется работающим в текущем старом запуске.
