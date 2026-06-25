import sys
# from cv2 import imshow, destroyAllWindows, waitKey
from numpy import asanyarray, array
import pyrealsense2 as rs
# from matplotlib import pyplot as plt
import numpy as np
import time
import datetime
import os


def _run_qt_camera_viewer(camera, data_save: str) -> int:
    import cv2
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QImage, QPixmap
    from PyQt5.QtWidgets import QApplication, QLabel, QMainWindow

    def bgr_to_qpixmap(bgr_image):
        if bgr_image.ndim == 2:
            rgb_image = np.stack([bgr_image] * 3, axis=-1)
        else:
            rgb_image = bgr_image[:, :, ::-1].copy()
        height, width, channels = rgb_image.shape
        q_image = QImage(
            rgb_image.data,
            width,
            height,
            channels * width,
            QImage.Format_RGB888,
        )
        return QPixmap.fromImage(q_image.copy())

    class CameraWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Capture_Video")
            self.frame_count = 0
            self.last_color_image = None
            self.last_depth_image = None
            self.image_label = QLabel()
            self.image_label.setMinimumSize(480, 480)
            self.image_label.setAlignment(Qt.AlignCenter)
            self.setCentralWidget(self.image_label)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.update_frame)
            self.timer.start(30)
            self.resize(640, 480)

        def update_frame(self):
            depth_image, color_image = camera.get_img()
            self.last_depth_image = depth_image[:, 80:560].copy()
            self.last_color_image = color_image[:, 80:560, :].copy()
            pixmap = bgr_to_qpixmap(self.last_color_image).scaled(
                self.image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self.image_label.setPixmap(pixmap)

        def keyPressEvent(self, event):  # noqa: N802
            key = event.key()
            if (
                key == Qt.Key_S
                and self.last_color_image is not None
                and self.last_depth_image is not None
            ):
                base_path = os.path.join(data_save, f"background_{self.frame_count}")
                cv2.imwrite(f"{base_path}.png", self.last_color_image)
                cv2.imwrite(f"{base_path}_depth.png", self.last_depth_image)
                depth_vis = cv2.applyColorMap(
                    cv2.convertScaleAbs(self.last_depth_image, alpha=0.03),
                    cv2.COLORMAP_JET,
                )
                cv2.imwrite(f"{base_path}_depth_vis.png", depth_vis)
                self.frame_count += 1
                return
            if key == Qt.Key_Q:
                self.close()
                return
            super().keyPressEvent(event)

        def closeEvent(self, event):  # noqa: N802
            self.timer.stop()
            event.accept()

    app = QApplication(sys.argv)
    window = CameraWindow()
    window.update_frame()
    window.show()
    return app.exec_()


def _device_busy_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("busy", "occupied", "resource", "in use"))


class RS():
    def __init__(self, width, height, open_retries: int = 5, open_retry_delay_s: float = 0.5):
        self.width = width
        self.height = height
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, 30)

        last_exc = None
        for attempt in range(max(1, open_retries)):
            try:
                self.profile = self.pipeline.start(self.config)
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < open_retries and _device_busy_error(exc):
                    time.sleep(open_retry_delay_s)
                    continue
                raise
        else:
            if last_exc is not None:
                raise last_exc
        self.intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

        self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        # print(self.depth_scale)

        self.align_to = rs.stream.color
        self.align = rs.align(self.align_to)
        for i in range(5):
            self.pipeline.wait_for_frames()
        self.frames = self.pipeline.wait_for_frames()
        self.aligned_frames = self.align.process(self.frames)
        # self.decimator = rs.hole_filling_filter()
        # self.intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        
        print(self.intr)
        self.intr = np.array([
            [604.335, 0, 316.187],
            [0, 604.404, 248.611],
            [0, 0, 1]
            ])

        # 跳过启动时的绿屏
        depth_image, color_image = self.get_img()
        # imshow('start', color_image)
        # waitKey(1000)
        time.sleep(1)
        # destroyAllWindows()

    def get_img(self):
        """
        update the frame and align it, then get the depth and the RGB image
        :return: (depth, color)
        """
        self.frames = self.pipeline.wait_for_frames()
        self.aligned_frames = self.align.process(self.frames)
        depth_frame = self.aligned_frames.get_depth_frame()
        # depth_frame = self.decimator.process(depth_frame)
        color_frame = self.aligned_frames.get_color_frame()

        depth_image = asanyarray(depth_frame.get_data())
        color_image = asanyarray(color_frame.get_data())

        return depth_image, color_image

    def get_coordinate(self, x, y):
        """
        :param x: target position in the cv coordinate system, in pixel
        :param y:
        :return:(x, y, z) in meters in the camera coordinate system
        """
        pc = rs.pointcloud()
        points = rs.points()
        pc.map_to(self.aligned_frames.get_color_frame())
        points = pc.calculate(self.aligned_frames.get_depth_frame())
        vtx = asanyarray(points.get_vertices())
        # return np.vstack((vtx['f0'], vtx['f1'], vtx['f2'])).astype(np.float64).T
        central_point = int(y) * self.width + int(x)
        return float(vtx[central_point][0]), float(vtx[central_point][1]), float(vtx[central_point][2])

    def stop(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass


if __name__ == '__main__':
    dt = datetime.datetime.now().strftime('%y%m%d_%H%M%S')
    net_desc = 'real_png_{}'.format(dt)
    # data_save = '/home/jet/zoneyung/grasp_static'
    data_save = '/home/zh/zh/grasp_zy_py310/data/test'
    if not os.path.exists(data_save):
        os.makedirs(data_save)
    camera = RS(640, 480)
    try:
        sys.exit(_run_qt_camera_viewer(camera, data_save))
    finally:
        # 停止管道
        camera.stop()
    # plt.figure(1)
    # plt.imshow(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
    # plt.axis('off')
    # plt.figure(2)
    # plt.imshow(depth_img)
    # plt.axis('off')
    # plt.show()

    # plt.imshow(depth_img)
    # plt.axis('off')
    # plt.savefig(os.path.join(data_save, '{}.tiff'.format(dt)))
    # plt.show()
    # cv2.imshow('imgOri', depth_img)
    # cv2.waitKey(0)
    # depth_img = np.array(depth_img).astype(np.float32)
    # depth_img = cv2.copyMakeBorder(depth_img, 1, 1, 1, 1, cv2.BORDER_DEFAULT)
    # mask = (depth_img == 0).astype(np.uint8)
    #
    # depth_img = depth_img.astype(np.float32)  # Has to be float32, 64 not supported.
    # depth_img = cv2.inpaint(depth_img, mask, 1, cv2.INPAINT_NS)
    # # Back to original size and value range.
    # depth_img = depth_img[1:-1, 1:-1]
    # depth_img = cv2.GaussianBlur(depth_img, (3, 3), 0) / 1000
    # c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)

    # cv2.imwrite(os.path.join(data_save, '{}.png'.format(dt)),
    #             color_img)
    # cv2.imwrite(os.path.join(data_save, '{}d.tiff'.format(dt)),
    #             depth_img)
    # time.sleep(5)
    # cv2.imwrite('c.png', c)
    # d, c = rs.get_img()
    # # import numpy as np
    # # print(np.max(d), np.min(d))
    # # import cv2
    # depth_img = d / 1000
    # depth_img = np.array(depth_img).astype(np.float32)
    # depth_img = cv2.copyMakeBorder(depth_img, 1, 1, 1, 1, cv2.BORDER_DEFAULT)
    # mask = (depth_img == 0).astype(np.uint8)
    #
    # depth_img = depth_img.astype(np.float32)  # Has to be float32, 64 not supported.
    # depth_img = cv2.inpaint(depth_img, mask, 1, cv2.INPAINT_NS)
    # # Back to original size and value range.
    # depth_img = depth_img[1:-1, 1:-1]
    # # cv2.imshow('d', d/1000)
    # # cv2.imshow('c', c)
    # # cv2.waitKey(0)
    # plt.figure(1)
    # plt.imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    # plt.axis('off')
    # plt.figure(2)
    # plt.imshow(depth_img, cmap='bone')
    # plt.axis('off')
    # plt.show()


