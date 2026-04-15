from copy import deepcopy

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
import numpy as np

from droid.misc.parameters import hand_camera_id
from droid.misc.time import time_ms

try:
    import pyrealsense2 as rs
except ModuleNotFoundError:
    rs = None
    print("WARNING: pyrealsense2 not installed. RealSense cameras will not be available.")


def gather_realsense_cameras():
    all_cameras = []
    if rs is None:
        return []

    try:
        ctx = rs.context()
        devices = ctx.query_devices()
    except Exception:
        return []

    for dev in devices:
        serial = dev.get_info(rs.camera_info.serial_number)
        cam = RealSenseCamera(serial)
        all_cameras.append(cam)

    return all_cameras


resize_func_map = {"cv2": (cv2.resize if cv2 is not None else None), None: None}

standard_params = dict(width=640, height=480, fps=30)
advanced_params = dict(width=1280, height=720, fps=30)


class RealSenseCamera:
    def __init__(self, serial_number):
        self.serial_number = str(serial_number)
        self.is_hand_camera = self.serial_number == hand_camera_id
        self.high_res_calibration = False
        self.current_mode = None
        self._current_params = None
        self._intriniscs = {}

        # pipeline related
        self._pipeline = None
        self._config = None
        self._profile = None
        self._align = None
        self._recording_filename = None

        # reading params
        self.traj_image = True
        self.traj_concatenate_images = False
        self.traj_resolution = (0, 0)
        self.depth = False
        self.pointcloud = False
        self.resize_func = None

        print("Opening RealSense: ", self.serial_number)

    def enable_advanced_calibration(self):
        self.high_res_calibration = True

    def disable_advanced_calibration(self):
        self.high_res_calibration = False

    def set_reading_parameters(
        self,
        image=True,
        depth=False,
        pointcloud=False,
        concatenate_images=False,
        resolution=(0, 0),
        resize_func=None,
    ):
        # Non-permanent
        self.traj_image = image
        self.traj_concatenate_images = concatenate_images
        self.traj_resolution = resolution

        # Permanent
        self.depth = depth
        self.pointcloud = pointcloud
        self.resize_func = resize_func_map[resize_func]

    def set_calibration_mode(self):
        self.image = True
        self.concatenate_images = False
        self.skip_reading = False

        change_settings_1 = (self.high_res_calibration) and (self._current_params != advanced_params)
        change_settings_2 = (not self.high_res_calibration) and (self._current_params != standard_params)
        if change_settings_1:
            self._configure_camera(advanced_params)
        if change_settings_2:
            self._configure_camera(standard_params)
        self.current_mode = "calibration"

    def set_trajectory_mode(self):
        self.image = self.traj_image
        self.concatenate_images = self.traj_concatenate_images
        self.skip_reading = not any([self.image, self.depth, self.pointcloud])

        if self.resize_func is None and self.traj_resolution != (0, 0):
            params = dict(width=self.traj_resolution[0], height=self.traj_resolution[1], fps=30)
        else:
            params = standard_params

        change_settings = self._current_params != params
        if change_settings:
            self._configure_camera(params)
        self.current_mode = "trajectory"

    def _configure_camera(self, init_params):
        # stop existing
        self.disable_camera()

        if rs is None:
            self._current_params = None
            return

        self._pipeline = rs.pipeline()
        self._config = rs.config()
        # identify device by serial
        try:
            self._config.enable_device(self.serial_number)
        except Exception:
            # some environments may not support enable_device; ignore and try
            pass

        w = init_params.get("width", 640)
        h = init_params.get("height", 480)
        fps = init_params.get("fps", 30)
        self._config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        if self.depth:
            self._config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)

        if self._recording_filename is not None:
            self._config.enable_record_to_file(self._recording_filename)

        self._profile = self._pipeline.start(self._config)
        # optional align depth to color
        try:
            self._align = rs.align(rs.stream.color)
        except Exception:
            self._align = None

        # save intrinsics
        color_profile = self._profile.get_stream(rs.stream.color).as_video_stream_profile()
        c_intr = color_profile.get_intrinsics()
        camM = np.array([[c_intr.fx, 0, c_intr.ppx], [0, c_intr.fy, c_intr.ppy], [0, 0, 1]])
        dist = np.array(c_intr.coeffs)

        # depth intrinsics (if present) fallback to color intrinsics
        intrinsics = {
            self.serial_number + "_left": {"cameraMatrix": camM, "distCoeffs": dist},
            self.serial_number + "_right": {"cameraMatrix": camM, "distCoeffs": dist},
        }
        self._intrinsics = intrinsics
        self._current_params = init_params

    def _process_frame(self, frame):
        if frame is None:
            return None
        frame = deepcopy(frame)
        if self.resizer_resolution == (0, 0) or self.resize_func is None:
            return frame
        return self.resize_func(frame, self.resizer_resolution)

    def read_camera(self):
        if self.skip_reading:
            return {}, {}

        timestamp_dict = {self.serial_number + "_read_start": time_ms()}

        if rs is None or self._pipeline is None:
            return {}, {}

        try:
            frames = self._pipeline.wait_for_frames(timeout_ms=500)
        except Exception:
            return None

        timestamp_dict[self.serial_number + "_read_end"] = time_ms()

        if self._align is not None:
            try:
                frames = self._align.process(frames)
            except Exception:
                pass

        color = frames.get_color_frame()
        depth = frames.get_depth_frame() if self.depth else None

        data_dict = {}
        if self.image and color:
            img = np.asanyarray(color.get_data())
            if self.concatenate_images and depth is not None:
                # stack color and depth as two-channel visualization
                d = np.asanyarray(depth.get_data())
                # normalize depth to 8-bit for visualization
                d_vis = (d / (d.max() + 1e-6) * 255).astype(np.uint8)
                if cv2 is not None:
                    d_vis = cv2.cvtColor(d_vis, cv2.COLOR_GRAY2BGR)
                else:
                    # fallback: make 3-channel by stacking
                    d_vis = np.stack([d_vis, d_vis, d_vis], axis=-1)
                combined = np.hstack([img, d_vis])
                data_dict["image"] = {self.serial_number: self._process_frame(combined)}
            else:
                data_dict["image"] = {self.serial_number + "_left": self._process_frame(img)}

        if self.depth and depth:
            data_dict.setdefault("depth", {})[self.serial_number + "_right"] = np.asanyarray(depth.get_data()).copy()

        # timestamps from frames are not easily accessible here; use local timestamps
        timestamp_dict[self.serial_number + "_frame_received"] = time_ms()
        timestamp_dict[self.serial_number + "_estimated_capture"] = timestamp_dict[self.serial_number + "_frame_received"]

        return data_dict, timestamp_dict

    def start_recording(self, filename):
        # Restart pipeline with recording enabled
        if rs is None:
            raise RuntimeError("pyrealsense2 not available")
        # stop current
        self._recording_filename = filename
        # reconfigure to enable recording
        self._configure_camera(self._current_params or standard_params)

    def stop_recording(self):
        # stopping recording means restarting without record
        self._recording_filename = None
        if self._current_params:
            self._configure_camera(self._current_params)

    def get_intrinsics(self):
        return deepcopy(self._intrinsics)

    def disable_camera(self):
        if self.current_mode == "disabled":
            return
        if hasattr(self, "_pipeline") and self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
            self._profile = None
            self._current_params = None
        self.current_mode = "disabled"

    def is_running(self):
        return self.current_mode != "disabled"
