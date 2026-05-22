"""RealSense 相机生命周期管理（单进程内）。

设计要点：
- **独占**：同一时刻只允许一个持有者打开 pipeline（主界面预览 或 子界面进程，不能并存）。
- **显式释放**：进入需要相机的子界面前，主界面必须 ``stop_preview()``；子进程退出后再 ``start_preview()``。
- **信号通知**：用 Qt 信号把「就绪 / 已释放 / 帧 / 错误」通知 UI，避免在 GUI 线程里阻塞打开设备。

子界面若以 ``subprocess`` 独立进程运行，无法共享本模块单例；由主界面在启动子进程前释放、退出后重启即可。
"""
from __future__ import annotations

import time
from typing import Optional, Tuple

import numpy as np
from PyQt5.QtCore import QObject, QThread, pyqtSignal


class RealSenseCamera:
    """轻量 RealSense 封装，与 ``camera.RS`` 接口一致（get_img / stop）。"""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        import pyrealsense2 as rs

        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self._profile = self._pipeline.start(config)
        self._align = rs.align(rs.stream.color)
        for _ in range(5):
            self._pipeline.wait_for_frames()

    def get_img(self) -> Tuple[np.ndarray, np.ndarray]:
        frames = self._pipeline.wait_for_frames()
        aligned = self._align.process(frames)
        depth = np.asanyarray(aligned.get_depth_frame().get_data())
        color = np.asanyarray(aligned.get_color_frame().get_data())
        return depth, color

    def stop(self) -> None:
        try:
            self._pipeline.stop()
        except Exception:
            pass


class CameraInitWorker(QObject):
    """后台初始化 RealSense，避免阻塞 GUI 线程。"""

    init_done = pyqtSignal(bool, object)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self.fps = fps

    def run(self) -> None:
        try:
            cam = RealSenseCamera(self.width, self.height, self.fps)
            self.init_done.emit(True, cam)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
            self.init_done.emit(False, None)
        finally:
            self.finished.emit()


class CameraStreamWorker(QObject):
    """持续取流；须在独立 QThread 中运行。"""

    frame_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, camera: RealSenseCamera) -> None:
        super().__init__()
        self.camera = camera
        self._running = False

    def run(self) -> None:
        self._running = True
        while self._running:
            try:
                _, color = self.camera.get_img()
                self.frame_ready.emit(color)
            except Exception as exc:
                if self._running:
                    self.error_occurred.emit(str(exc))
                time.sleep(0.2)
            time.sleep(0.03)
        self.finished.emit()

    def stop(self) -> None:
        self._running = False


class CameraLifecycle(QObject):
    """主界面相机预览生命周期（启动 / 停止 / 状态查询）。

    信号
    ----
    preview_started : 预览已成功启动
    preview_stopped : 预览已停止且 pipeline 已释放
    frame_ready : BGR 帧
    error_occurred : 错误信息（不导致进程退出）
    """

    preview_started = pyqtSignal()
    preview_stopped = pyqtSignal()
    frame_ready = pyqtSignal(object)
    error_occurred = pyqtSignal(str)

    # RealSense 释放后建议等待，避免子进程立刻 open 仍报 busy
    RELEASE_GRACE_S = 0.35

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._camera: Optional[RealSenseCamera] = None
        self._init_thread: Optional[QThread] = None
        self._init_worker: Optional[CameraInitWorker] = None
        self._stream_thread: Optional[QThread] = None
        self._stream_worker: Optional[CameraStreamWorker] = None
        self._starting = False
        self._stopping = False

    @property
    def is_active(self) -> bool:
        return self._camera is not None

    @property
    def is_busy(self) -> bool:
        return self._starting or self._stopping or self.is_active

    def start_preview(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        """异步启动预览（若已在运行或正在启停则忽略）。"""
        if self.is_busy or (
            self._init_thread is not None and self._init_thread.isRunning()
        ):
            return
        self._starting = True
        self._init_thread = QThread(self)
        worker = CameraInitWorker(width, height, fps)
        worker.moveToThread(self._init_thread)
        self._init_thread.started.connect(worker.run)
        worker.init_done.connect(self._on_init_done)
        worker.error_occurred.connect(self.error_occurred)
        worker.finished.connect(self._init_thread.quit)
        self._init_worker = worker
        self._init_thread.start()

    def _on_init_done(self, ok: bool, camera: object) -> None:
        self._starting = False
        if not ok or camera is None:
            return
        self._camera = camera
        self._stream_thread = QThread(self)
        worker = CameraStreamWorker(self._camera)
        worker.moveToThread(self._stream_thread)
        self._stream_thread.started.connect(worker.run)
        worker.frame_ready.connect(self.frame_ready)
        worker.error_occurred.connect(self.error_occurred)
        worker.finished.connect(self._stream_thread.quit)
        self._stream_worker = worker
        self._stream_thread.start()
        self.preview_started.emit()

    def stop_preview(self, timeout_ms: int = 3000) -> bool:
        """同步停止预览并释放设备；返回是否成功（失败也不抛异常）。"""
        if self._stopping:
            return False
        self._stopping = True
        ok = True
        try:
            if self._stream_worker is not None:
                self._stream_worker.stop()
            if self._stream_thread is not None:
                self._stream_thread.quit()
                if not self._stream_thread.wait(timeout_ms):
                    ok = False
                    self.error_occurred.emit("相机取流线程停止超时")
            if self._camera is not None:
                try:
                    self._camera.stop()
                except Exception as exc:
                    ok = False
                    self.error_occurred.emit(f"pipeline.stop 失败: {exc}")
                finally:
                    self._camera = None
            if self._init_thread is not None and self._init_thread.isRunning():
                self._init_thread.quit()
                self._init_thread.wait(min(timeout_ms, 1500))
            time.sleep(self.RELEASE_GRACE_S)
        finally:
            self._stream_worker = None
            self._stream_thread = None
            self._init_worker = None
            self._init_thread = None
            self._starting = False
            self._stopping = False
            self.preview_stopped.emit()
        return ok


def open_realsense_with_retry(
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    retries: int = 5,
    delay_s: float = 0.5,
) -> RealSenseCamera:
    """子界面进程用：设备忙时重试，降低「刚被主界面释放」时的偶发失败。"""
    last_exc: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            return RealSenseCamera(width, height, fps)
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "busy" in msg or "occupied" in msg or "resource" in msg:
                time.sleep(delay_s)
                continue
            raise
    assert last_exc is not None
    raise last_exc
