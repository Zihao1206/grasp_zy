# Project Name

RM65 Vision Robotic Grasping System

## What it is

This is a vision-guided robotic sorting and grasping project for an RM65 robot arm working with a CTU/AGV station. It runs on a Jetson Orin NX-style deployment, uses an Intel RealSense camera for RGB-D perception, detects target objects, estimates grasp poses, and commands the robot arm plus electric gripper to pick objects from a bin and place them into a target area.

The repository is not a single clean library. It is a field-deployed robotics codebase containing the main production path, PyQt control panels, calibration and labeling tools, ROS2 experiments, model training/inference utilities, GraspNet baseline code, hardware SDK bindings, and historical scripts.

## Goal

The practical goal is reliable automated sorting:

- receive sorting commands from CTU over a custom TCP binary protocol;
- initialize camera, robot arm, gripper, and neural models;
- detect a requested item class in the bin;
- compute a feasible grasp point, angle, width, and robot pose;
- execute pick-and-place with collision recovery and empty-grasp handling;
- report object count, grasp start, grasp complete, heartbeat, and error states back to CTU.

The engineering goal is to make the system safe and repeatable enough for on-site operation: avoid duplicate grasp starts, avoid CTU movement while the robot is still moving, keep calibration/configuration traceable, and make GUI/mock testing possible without real hardware.

## Current status

The main documented production chain is:

`RunGraspd.service` -> `ctu_conn.py` -> `Grasp` object -> RealSense + RM65 + gripper + AI models -> wait for CTU commands.

Important current implementation notes:

- `ctu_conn.py` is the CTU communication service. It imports `Grasp` from `grasp_zy_zhiyuanv1.py`.
- `grasp_zy_zhiyuan1215.py` is a newer/important grasp implementation with collision recovery, empty-grasp detection, RealSense setup, MMDetection loading, and GGCNN-style grasp model loading.
- `grasp_gui_v2.py` provides a PyQt5 grasp control GUI with mock mode and GUI tests.
- `main_dashboard.py` provides a larger PyQt5 dashboard for function panels, robot controls, logs, and camera display.
- `doc/CTU机械臂碰撞问题修复说明.md` documents a recent CTU/robot collision timing fix in `ctu_conn.py`.
- `graspnet-baseline/` is included as a separate GraspNet implementation/integration area.
- There are tests under `tests/gui/` and `Ros2/tests/`, but the hardware-dependent production path cannot be fully validated without RealSense, RM65, gripper, model files, and networked CTU/MOXA.
- The current git working tree already has pre-existing changes: `grasp_zy_zhiyuan1215.py` modified, `VLM_robotic/` untracked, `data_try/Labels/` untracked, and the CTU collision fix document untracked.

## Tech stack

- Language: Python 3.x, with Python 3.10-specific requirements in `requiments/requirements310.txt`.
- Deep learning: PyTorch, torchvision, MMDetection, MMCV, MMEngine.
- Grasp generation: custom `AugmentCNN` / GQ-CNN-like model code under `models/gqcnn_server/`, plus GraspNet baseline under `graspnet-baseline/`.
- Vision and geometry: OpenCV, NumPy, SciPy, scikit-image, transforms3d, RealSense SDK (`pyrealsense2`).
- Hardware: Intel RealSense D435/D435i style RGB-D camera, RM65 robot arm SDK, Zhiyuan electric gripper.
- GUI: PyQt5, pytest-qt for GUI tests.
- Communication: custom TCP binary protocol with SOF/LEN/DATA/CRC framing, CTU/MOXA endpoint around `192.168.127.253:8899`.
- Deployment: Ubuntu/Jetson environment, conda environment commonly named `zy_torch`, optional systemd service `RunGraspd.service`.
- ROS2: experimental/service test code under `Ros2/`.

## Key modules

- `ctu_conn.py`: CTU TCP client/service. Handles reconnect, heartbeat, listener thread, start command filtering, grasp execution thread, robot-settle wait, completion/error reporting, and speed updates.
- `ctu_protocol.py`: binary protocol encoder/decoder. Defines command IDs such as `CTU_GRASP_START`, `CTU_GRASP_SPEED`, `GRASP_COUNT`, `GRASP_START`, `GRASP_OVER`, `GRASP_ERR`, and heartbeat.
- `grasp_zy_zhiyuanv1.py`: production `Grasp` implementation currently imported by `ctu_conn.py`.
- `grasp_zy_zhiyuan1215.py`: newer/active grasp implementation with RealSense capture, object detection, grasp model inference, coordinate transforms, inverse kinematics, collision recovery, and empty-grasp checks.
- `camera.py`: RealSense wrapper that starts aligned depth/color streams, returns images, and queries 3D camera coordinates.
- `camera_manager.py`: lifecycle and retry handling for camera usage in GUI/subprocess contexts.
- `gripper_zhiyuan.py`: gripper control wrapper.
- `config.py`: calibration and motion parameters, including camera-to-base transform, TCP compensation, slope flags, ROI bounds, robot speed, target type, and Z descent depth.
- `grasp_gui_v2.py`: PyQt5 grasp workflow UI with mock hardware mode, state machine, workers, preview/confirm/replan/cancel/pause/stop behavior.
- `main_dashboard.py`: PyQt5 main dashboard with function tiles, robot control widgets, logging, and camera display.
- `labeling_gui.py`: dataset labeling GUI.
- `calibration_gui.py`: calibration UI/tooling.
- `models/gqcnn_server/`: custom grasp model components.
- `models/mmdetection/`: vendored or local MMDetection tree/configs.
- `graspnet-baseline/`: GraspNet baseline model, dataset, CUDA extensions, wrappers, demos, and integration notes.
- `Ros2/`: ROS2 examples, comparison docs, and service tests.

## Important files or folders

- `README.md`: high-level project overview, install notes, object classes, CTU protocol summary, network settings, safety notes.
- `USAGE_GUIDE.md`: operator-facing deployment and usage manual.
- `RunGraspd.service`: systemd service definition for field deployment.
- `doc/RunGraspd.service_manual.md`: service deployment/path guide.
- `doc/CTU机械臂碰撞问题修复说明.md`: analysis and fix notes for CTU/robot timing collision issue.
- `requirements.txt`: general dependency list.
- `requiments/requirements310.txt`: Python 3.10-oriented dependency list.
- `requirements_graspnet.txt`: GraspNet-specific dependencies.
- `tests/gui/`: GUI mock tests for state machine, window behavior, shutdown, workers, and cancel flows.
- `Test/Code/`: older manual test/control scripts for robotic arm, gripper, detection, and ANN.
- `data_try/`, `dataset/`, `prepare/`: sample data, label/assets, and dataset conversion/preparation scripts.
- `outputs/`, `real_output/`, `logs/`: runtime/debug output locations.
- `robotic_arm_package/`, `Robotic_Arm` imports, `libRM_Base.so.1.0.0`: robot SDK/runtime integration pieces.
- `graspnetAPI/`: local GraspNet API dependency area.
- `VLM_robotic/`: untracked folder in current working tree; likely a separate or new visual-language robotic experiment.

## Current problems

- Hardware coupling is high. RealSense, RM65 SDK, gripper, model checkpoints, CUDA, and network endpoints are often imported or initialized directly.
- Multiple similar grasp scripts exist (`grasp_zy_zhiyuanv1.py`, `grasp_zy_zhiyuan1215.py`, older copies under `others/`), so the true production entry point must be checked before editing.
- Some docs and code disagree on Python version and entry names: README mentions Python 3.8 and older commands, while this checkout has Python 3.10 requirements and active files with different names.
- Several paths and IPs are hard-coded for field deployment, especially robot IP `192.168.127.101`, CTU/MOXA IP `192.168.127.253`, model checkpoint paths, dataset paths, and historical `/home/jet/...` paths in older utilities.
- `ctu_protocol.py` currently has `validate_crc16()` returning `True` unconditionally, so CRC checking is effectively disabled.
- `CmdSegmentLen[CmdID.HEARTBEAT]` is set to `0x99`, which looks inconsistent with the 3-byte command segment pattern used elsewhere.
- CTU/robot safety has been a recent issue. `ctu_conn.py` includes thread, cooldown, and settle fixes, but this needs field validation with real CTU retry behavior.
- Test coverage is strongest around GUI mock behavior. Core CTU protocol parsing, CTU command sequencing, robot safety transitions, and hardware abstraction are lightly or manually tested.
- The repository contains large vendored/external code and historical scripts, making search noisy and increasing risk of editing the wrong file.
- Current working tree is dirty before this summary was added; avoid assuming all changes are from the current task.

## Next steps

- Decide and document the canonical production grasp module: either keep `ctu_conn.py` on `grasp_zy_zhiyuanv1.py` or migrate it deliberately to `grasp_zy_zhiyuan1215.py`.
- Add focused unit tests for `ctu_protocol.py`, especially CRC validation, frame segmentation, unknown commands, malformed frames, and heartbeat.
- Add mock-based tests for `ctu_conn.py`: duplicate `CTU_GRASP_START`, cooldown window, no-object path, exception path, `GRASP_OVER`/`GRASP_ERR` behavior, and speed command handling.
- Move field constants into one config layer: robot IP, CTU IP/port, model config/checkpoints, camera intrinsics, transforms, speeds, safe poses, and retry/cooldown timings.
- Create a clear runbook for the exact service entry point, conda environment, required model files, expected network, and hardware startup order.
- Separate hardware interfaces behind small adapters so GUI/tests can exercise logic without importing RealSense or RM SDK.
- Validate the CTU collision fix on real hardware with logs showing: start command received, duplicate start dropped, robot returned to init pose, arm idle confirmed, `GRASP_OVER` sent, cooldown entered.
- Clean or archive legacy scripts once production entry points are confirmed.
- Reconcile dependency files and Python version expectations.

## Do not ingest yet

- Do not ingest model weights, generated outputs, logs, `.pytest_cache`, `__pycache__`, or binary SDK files.
- Do not ingest the vendored `models/mmdetection/` tree unless specifically analyzing MMDetection internals; it dominates search results and is mostly third-party code.
- Do not ingest `graspnet-baseline/` wholesale unless the task is specifically about GraspNet. It is a separate baseline/integration area with CUDA extensions and its own docs.
- Do not assume untracked folders are stable project source without checking with the owner, especially `VLM_robotic/` and `data_try/Labels/`.
- Do not assume README commands are current without cross-checking `RunGraspd.service`, `ctu_conn.py`, and the actual production machine setup.
- Do not run hardware commands, service restarts, robot moves, gripper actions, or CTU network tests without explicit operator approval and a safe physical setup.
