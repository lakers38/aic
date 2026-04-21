# CheatCodeExpert.py

# Ground-truth oracle for training data generation.

# What it does:
# - Reuses CheatCode-style pose alignment against ground-truth TF.
# - Injects intentional XY misalignment for a fraction of episodes.
# - Retracts and retries when force exceeds a threshold or insertion stalls.
# - Records only official participant observations plus the exact pose target sent.

# Recommended launch:
#     /entrypoint.sh ground_truth:=true start_aic_engine:=true

# Recommended run:
#     pixi run ros2 run aic_model aic_model --ros-args \
#         -p use_sim_time:=true \
#         -p policy:=aic_example_policies.ros.CheatCodeExpert

import json
import math
import os
import random
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)

from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Point, Pose, Quaternion, Transform
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_slerp


class CheatCodeExpert(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)

        self._task: Optional[Task] = None
        # running sums of how of the tip is from the port target
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        self._max_integrator_windup = 0.05

        # Recording config.
        self._dataset_root = Path(
            os.getenv("AIC_EXPERT_DATASET_DIR", str(Path.home() / "aic_expert_dataset"))
        ).expanduser()
        self._dataset_root.mkdir(parents=True, exist_ok=True)

        # Behavior config.
        self._failure_rate = self._env_float("AIC_EXPERT_FAILURE_RATE", 0.20)
        self._failure_offset_m = self._env_float("AIC_EXPERT_FAILURE_OFFSET_M", 0.002)
        self._retry_jitter_m = self._env_float("AIC_EXPERT_RETRY_JITTER_M", 0.002)
        self._force_limit_n = self._env_float("AIC_EXPERT_FORCE_LIMIT_N", 17.0)
        self._stall_z_vel_threshold_mps = self._env_float(
            "AIC_EXPERT_STALL_Z_VEL_THRESHOLD_MPS", 0.001
        )
        self._stall_consecutive_steps = self._env_int(
            "AIC_EXPERT_STALL_CONSECUTIVE_STEPS", 0
        )
        self._max_retries = self._env_int("AIC_EXPERT_MAX_RETRIES", 3)

        # Motion config.
        self._hover_z_offset_m = self._env_float("AIC_EXPERT_HOVER_Z_OFFSET_M", 0.20)
        self._align_z_offset_m = self._env_float("AIC_EXPERT_ALIGN_Z_OFFSET_M", 0.05)
        self._insert_min_z_offset_m = self._env_float("AIC_EXPERT_INSERT_MIN_Z_OFFSET_M", -0.015)
        self._insert_step_m = self._env_float("AIC_EXPERT_INSERT_STEP_M", 0.0005)
        self._backoff_distance_m = self._env_float(
            "AIC_EXPERT_BACKOFF_DISTANCE_M", 0.03
        )
        self._control_dt_s = self._env_float("AIC_EXPERT_CONTROL_DT_S", 0.05)
        self._approach_steps = self._env_int("AIC_EXPERT_APPROACH_STEPS", 100)
        self._align_steps = self._env_int("AIC_EXPERT_ALIGN_STEPS", 40)
        self._stabilize_time_s = self._env_float("AIC_EXPERT_STABILIZE_TIME_S", 2.0)

        self._rng = random.Random(
            int(os.getenv("AIC_EXPERT_SEED", "0")) + os.getpid()
        )

        # Current episode recorder state.
        self._episode_dir: Optional[Path] = None
        self._steps_fp = None
        self._step_index = 0
        self._episode_meta: Optional[dict] = None

        self.get_logger().info(
            f"CheatCodeExpert dataset_root={self._dataset_root} force_limit_n={self._force_limit_n} max_retries={self._max_retries}"
        )

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        value = os.getenv(name)
        return float(value) if value is not None else default

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        value = os.getenv(name)
        return int(value) if value is not None else default

    def _wait_for_tf(
        self, target_frame: str, source_frame: str, timeout_sec: float = 10.0
    ) -> bool:
        start = self.time_now()
        timeout = Duration(seconds=timeout_sec)
        attempt = 0
        while (self.time_now() - start) < timeout:
            try:
                self._parent_node._tf_buffer.lookup_transform(
                    target_frame,
                    source_frame,
                    Time(),
                )

                return True
            except TransformException:
                if attempt % 20 == 0:
                    self.get_logger().info(
                        f"Waiting for transform '{source_frame}' -> '{target_frame}'..."
                    )
                attempt += 1
                self.sleep_for(0.1)
        self.get_logger().error(
            f"Transform '{source_frame}' not available after {timeout_sec}s"
        )

        return False

    def _lookup_transform(self, target_frame: str, source_frame: str):
        return self._parent_node._tf_buffer.lookup_transform(
            target_frame,
            source_frame,
            Time(),
        )

    def _current_gripper_pose(self) -> Pose:
        tf_stamped = self._lookup_transform("base_link", "gripper/tcp")
        return Pose(
            position=Point(
                x=tf_stamped.transform.translation.x,
                y=tf_stamped.transform.translation.y,
                z=tf_stamped.transform.translation.z,
            ),
            orientation=Quaternion(
                x=tf_stamped.transform.rotation.x,
                y=tf_stamped.transform.rotation.y,
                z=tf_stamped.transform.rotation.z,
                w=tf_stamped.transform.rotation.w,
            ),
        )

    def _random_xy_bias(self, magnitude_m: float) -> tuple[float, float]:
        theta = self._rng.uniform(0.0, 2.0 * math.pi)
        return magnitude_m * math.cos(theta), magnitude_m * math.sin(theta)

    def calc_gripper_pose(
        self, 
        port_transform: Transform,
        xy_bias: tuple[float, float] = (0.0, 0.0),
        slerp_fraction: float = 1.0,
        position_fraction: float = 1.0,
        z_offset: float = 0.1,
        reset_xy_integrator: bool = False,
    ) -> Pose:
        if self._task is None:
            raise RuntimeError("Task is not set before pose calculation")

        q_port = (
            port_transform.rotation.w,
            port_transform.rotation.x,
            port_transform.rotation.y,
            port_transform.rotation.z,
        )

        plug_tf_stamped = self._lookup_transform(
            "base_link",
            f"{self._task.cable_name}/{self._task.plug_name}_link",
        )
        q_plug = (
            plug_tf_stamped.transform.rotation.w,
            plug_tf_stamped.transform.rotation.x,
            plug_tf_stamped.transform.rotation.y,
            plug_tf_stamped.transform.rotation.z,
        )
        q_plug_inv = (-q_plug[0], q_plug[1], q_plug[2], q_plug[3])
        q_diff = quaternion_multiply(q_port, q_plug_inv)

        gripper_tf_stamped = self._lookup_transform("base_link", "gripper/tcp")
        q_gripper = (
            gripper_tf_stamped.transform.rotation.w,
            gripper_tf_stamped.transform.rotation.x,
            gripper_tf_stamped.transform.rotation.y,
            gripper_tf_stamped.transform.rotation.z
        )
        q_gripper_target = quaternion_multiply(q_diff, q_gripper)
        q_gripper_slerp = quaternion_slerp(q_gripper, q_gripper_target, slerp_fraction)
        if q_gripper_slerp is None:
            raise RuntimeError("Quaternion slerp failed")

        gripper_xyz = (
            gripper_tf_stamped.transform.translation.x,
            gripper_tf_stamped.transform.translation.y,
            gripper_tf_stamped.transform.translation.z,
        )

        port_xy = (
            port_transform.translation.x + xy_bias[0],
            port_transform.translation.y + xy_bias[1],
        )
        plug_xyz = (
            plug_tf_stamped.transform.translation.x,
            plug_tf_stamped.transform.translation.y,
            plug_tf_stamped.transform.translation.z,
        )
        plug_tip_gripper_offset = (
            gripper_xyz[0] - plug_xyz[0],
            gripper_xyz[1] - plug_xyz[1],
            gripper_xyz[2] - plug_xyz[2],
        )

        tip_x_error = port_xy[0] - plug_xyz[0]
        tip_y_error = port_xy[1] - plug_xyz[1]

        if reset_xy_integrator:
            self._tip_x_error_integrator = 0.0
            self._tip_y_error_integrator = 0.0
        else:
            self._tip_x_error_integrator = np.clip(
                self._tip_x_error_integrator + tip_x_error,
                -self._max_integrator_windup,
                self._max_integrator_windup,
            )
            self._tip_y_error_integrator = np.clip(
                self._tip_y_error_integrator + tip_y_error,
                -self._max_integrator_windup,
                self._max_integrator_windup,
            )
        

        i_gain = 0.15
        target_x = port_xy[0] + i_gain * self._tip_x_error_integrator
        target_y = port_xy[1] + i_gain * self._tip_y_error_integrator
        target_z = port_transform.translation.z + z_offset - plug_tip_gripper_offset[2]

        blend_xyz = (
            position_fraction * target_x + (1.0 - position_fraction) * gripper_xyz[0],
            position_fraction * target_y + (1.0 - position_fraction) * gripper_xyz[1],
            position_fraction * target_z + (1.0 - position_fraction) * gripper_xyz[2],
        )

        return Pose(
            position = Point(x=blend_xyz[0], y=blend_xyz[1], z=blend_xyz[2]),
            orientation=Quaternion(
                w = q_gripper_slerp[0],
                x = q_gripper_slerp[1],
                y = q_gripper_slerp[2],
                z = q_gripper_slerp[3],
            ),
        )

    def _ros_image_to_bgr(self, image_msg) -> np.ndarray:
        img = np.frombuffer(image_msg.data, dtype=np.uint8).reshape(
            image_msg.height, image_msg.width, -1
        )
        if image_msg.encoding == "rgb8":
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if image_msg.encoding == "bgr8":
            return img
        if img.shape[-1] == 3:
            return img
        raise ValueError(f"Unsupported image encoding: {image_msg.encoding}")

    def _start_episode(self, task: Task, intentional_failure: bool) -> None:
        episode_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        self._episode_dir = self._dataset_root / episode_id
        (self._episode_dir / "left").mkdir(parents=True, exist_ok=True)
        (self._episode_dir / "center").mkdir(parents=True, exist_ok=True)
        (self._episode_dir / "right").mkdir(parents=True, exist_ok=True)
        self._steps_fp = open(self._episode_dir / "steps.jsonl", "w", buffering=1)
        self._step_index = 0
        self._episode_meta = {
            "episode_id": episode_id,
            "task": {
                "id": task.id,
                "cable_type": task.cable_type,
                "cable_name": task.cable_name,
                "plug_type": task.plug_type,
                "plug_name": task.plug_name,
                "port_type": task.port_type,
                "port_name": task.port_name,
                "target_module_name": task.target_module_name,
                "time_limit": int(task.time_limit),
            },
            "intentional_failure": intentional_failure,
            "failure_rate": self._failure_rate,
            "failure_offset_m": self._failure_offset_m,
            "force_limit_n": self._force_limit_n,
            "retry_jitter_m": self._retry_jitter_m,
            "max_retries": self._max_retries,
            "started_wall_time": time.time(),
        }
        with open(self._episode_dir / "metadata.json", "w") as fp:
            json.dump(self._episode_meta, fp, indent=2)

    def _finish_episode(self, success: bool, retries_used: int, end_reason: str) -> None:
        if self._episode_dir is None:
            return 
        if self._episode_meta is None:
            raise RuntimeError("Recorder metadata is not initialized")
        
        self._episode_meta["success"] = success
        self._episode_meta["retries_used"] = retries_used
        self._episode_meta["end_reason"] = end_reason
        self._episode_meta["finished_wall_time"] = time.time()
        self._episode_meta["num_steps"] = self._step_index
        with open(self._episode_dir / "metadata.json", "w") as fp:
            json.dump(self._episode_meta, fp, indent=2)
        if self._steps_fp is not None:
            self._steps_fp.close()
            self._steps_fp = None
    
    def _save_step_images(self, obs: Observation, step_idx: int) -> dict[str, str]:
        if self._episode_dir is None:
            raise RuntimeError("Recorder episode directory is not initialized")

        left_rel = f"left/{step_idx:06d}.jpg"
        center_rel = f"center/{step_idx:06d}.jpg"
        right_rel = f"right/{step_idx:06d}.jpg"

        if not cv2.imwrite(
            str(self._episode_dir / center_rel),
            self._ros_image_to_bgr(obs.center_image),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        ):
            raise RuntimeError(f"Failed to write image: {center_rel}")
        if not cv2.imwrite(
            str(self._episode_dir / left_rel),
            self._ros_image_to_bgr(obs.left_image),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        ):
            raise RuntimeError(f"Failed to write image: {left_rel}")
        if not cv2.imwrite(
            str(self._episode_dir / right_rel),
            self._ros_image_to_bgr(obs.right_image),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        ):
            raise RuntimeError(f"Failed to write image: {right_rel}")

        return {
            "left_image": left_rel,
            "center_image": center_rel,
            "right_image": right_rel,
        }

    def _record_step(
        self,
        obs: Optional[Observation],
        phase: str,
        retry_index: int,
        commanded_pose: Pose,
        z_offset: float,
        xy_bias: tuple[float, float],
        note: str = "",
    ) -> None:
        if self._episode_dir is None or self._steps_fp is None:
            raise RuntimeError("Recorder is not initialized for this episode")
        if obs is None:
            raise RuntimeError("Cannot record step without an observation")

        image_paths = self._save_step_images(obs, self._step_index)

        force = obs.wrist_wrench.wrench.force
        torque = obs.wrist_wrench.wrench.torque
        ctrl = obs.controller_state

        row = {
            "step_index": self._step_index,
            "phase": phase,
            "retry_index": retry_index,
            "note": note,
            "sim_time_sec": float(
                obs.center_image.header.stamp.sec
                + obs.center_image.header.stamp.nanosec / 1e9
            ),
            "command": {
                "target_pose": {
                    "position": {
                        "x": float(commanded_pose.position.x),
                        "y": float(commanded_pose.position.y),
                        "z": float(commanded_pose.position.z),
                    },
                    "orientation": {
                        "x": float(commanded_pose.orientation.x),
                        "y": float(commanded_pose.orientation.y),
                        "z": float(commanded_pose.orientation.z),
                        "w": float(commanded_pose.orientation.w),
                    },
                },
                "z_offset": float(z_offset),
                "xy_bias_m": [float(xy_bias[0]), float(xy_bias[1])],                
            },
            "observation": {
                "joint_positions": [float(x) for x in obs.joint_states.position[:6]],
                "joint_velocities": [float(x) for x in obs.joint_states.velocity[:6]],
                "wrist_wrench": {
                    "force": {
                        "x": float(force.x),
                        "y": float(force.y),
                        "z": float(force.z),
                    },
                    "torque": {
                        "x": float(torque.x),
                        "y": float(torque.y),
                        "z": float(torque.z),
                    },
                },
                "tcp_pose": {
                    "position": {
                        "x": float(ctrl.tcp_pose.position.x),
                        "y": float(ctrl.tcp_pose.position.y),
                        "z": float(ctrl.tcp_pose.position.z),
                    },
                    "orientation": {
                        "x": float(ctrl.tcp_pose.orientation.x),
                        "y": float(ctrl.tcp_pose.orientation.y),
                        "z": float(ctrl.tcp_pose.orientation.z),
                        "w": float(ctrl.tcp_pose.orientation.w),
                    },
                },
                "tcp_velocity": {
                    "linear": {
                        "x": float(ctrl.tcp_velocity.linear.x),
                        "y": float(ctrl.tcp_velocity.linear.y),
                        "z": float(ctrl.tcp_velocity.linear.z),
                    },
                    "angular": {
                        "x": float(ctrl.tcp_velocity.angular.x),
                        "y": float(ctrl.tcp_velocity.angular.y),
                        "z": float(ctrl.tcp_velocity.angular.z),
                    },
                },
                "tcp_error": [float(x) for x in ctrl.tcp_error],
                "images": image_paths,
            },
        }

        self._steps_fp.write(json.dumps(row) + "\n")
        self._step_index += 1

    def _command_pose_and_record(
        self,
        move_robot: MoveRobotCallback,
        obs: Optional[Observation],
        pose: Pose,
        phase: str,
        retry_index: int,
        z_offset: float,
        xy_bias: tuple[float, float],
        note: str = "",
    ) -> None:
        self.set_pose_target(move_robot=move_robot, pose=pose)
        self._record_step(obs=obs, phase=phase, retry_index=retry_index, commanded_pose=pose,z_offset=z_offset, xy_bias=xy_bias, note=note)

    def _force_magnitude(self, obs: Observation) -> float:
        f = obs.wrist_wrench.wrench.force
        return float(np.linalg.norm([f.x, f.y, f.z]))

    def _approach(
        self,
        get_observation: GetObservationCallback, 
        move_robot: MoveRobotCallback,
        port_transform: Transform,
        hover_z_offset: float,
    ) -> None:
        for t in range(self._approach_steps):
            obs = get_observation()
            interp_fraction = t / float(self._approach_steps)
            try:
                pose = self.calc_gripper_pose(
                    port_transform=port_transform,
                    xy_bias=(0.0, 0.0),
                    slerp_fraction=interp_fraction,
                    position_fraction=interp_fraction,
                    z_offset=hover_z_offset,
                    reset_xy_integrator=True,
                )
                self._command_pose_and_record(
                    move_robot=move_robot,
                    obs=obs,
                    pose=pose,
                    phase="approach",
                    retry_index=0,
                    z_offset=hover_z_offset,
                    xy_bias=(0.0, 0.0),
                )
            except TransformException as ex:
                self.get_logger().warn(f"TF lookup failed during approach: {ex}")
            self.sleep_for(self._control_dt_s)

    def _align(
        self,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        port_transform: Transform,
        xy_bias: tuple[float, float],
        retry_index: int,
    ) -> None:
        for step in range(self._align_steps):
            obs = get_observation()
            try:
                pose = self.calc_gripper_pose(
                    port_transform=port_transform,
                    xy_bias=xy_bias,
                    slerp_fraction=1.0,
                    position_fraction=1.0,
                    z_offset=self._align_z_offset_m,
                    reset_xy_integrator=(step == 0),
                )

                self._command_pose_and_record(move_robot=move_robot, obs=obs, pose=pose, phase="align", retry_index=retry_index, z_offset=self._align_z_offset_m, xy_bias=xy_bias,)
            except TransformException as ex:
                self.get_logger().warn(f"TF lookup failed during align: {ex}")
            self.sleep_for(self._control_dt_s)

    def _retract(
        self,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        retry_index: int,
    ) -> None:
        try:
            current_pose = self._current_gripper_pose()
        except TransformException as ex:
            self.get_logger().warn(f"TF lookup failed during retract start: {ex}")
            return

        target_pose = Pose(
            position=Point(
                x=current_pose.position.x,
                y=current_pose.position.y,
                z=current_pose.position.z + self._backoff_distance_m,
            ),
            orientation=current_pose.orientation,
        )

        retract_steps = max(1, int(self._backoff_distance_m / 0.002))
        for i in range(retract_steps):
            alpha = (i + 1) / float(retract_steps)
            pose = Pose(
                position=Point(
                    x=current_pose.position.x,
                    y=current_pose.position.y,
                    z=(1.0 - alpha) * current_pose.position.z
                    + alpha * target_pose.position.z,
                ),
                orientation=current_pose.orientation,
            )
            obs = get_observation()
            self._command_pose_and_record(
                move_robot=move_robot,
                obs=obs,
                pose=pose,
                phase="retract",
                retry_index=retry_index,
                z_offset=0.0,
                xy_bias=(0.0, 0.0),
            )
            self.sleep_for(self._control_dt_s)

    def _insert_attempt(
        self,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        port_transform: Transform,
        xy_bias: tuple[float, float],
        retry_index: int,
    ) -> tuple[bool, str]:
        z_offset = self._align_z_offset_m
        stall_counter = 0

        while z_offset > self._insert_min_z_offset_m:
            obs = get_observation()
            if obs is None:
                self.sleep_for(self._control_dt_s)
                continue

            force_mag = self._force_magnitude(obs)
            vz = float(obs.controller_state.tcp_velocity.linear.z)

            if z_offset < 0.03 and force_mag > self._force_limit_n:
                self.get_logger().warn(
                    f"Force limit triggered: {force_mag: .2f} N > {self._force_limit_n: .2f} N"
                )
                return False, "force_limit"

            if self._stall_consecutive_steps > 0 and z_offset < 0.03:
                if abs(vz) < self._stall_z_vel_threshold_mps:
                    stall_counter += 1
                else:
                    stall_counter = 0

            if (
                self._stall_consecutive_steps > 0
                and stall_counter >= self._stall_consecutive_steps
            ):
                self.get_logger().warn(
                    f"Z-stall triggered: |vz|={abs(vz):.5f} for {stall_counter} consecutive steps"
                )
                return False, "z_stall"

            try:
                pose = self.calc_gripper_pose(
                    port_transform=port_transform,
                    xy_bias=xy_bias,
                    slerp_fraction=1.0,
                    position_fraction=1.0,
                    z_offset=z_offset,
                    reset_xy_integrator=False,
                )
                self._command_pose_and_record(
                    move_robot=move_robot,
                    obs=obs,
                    pose=pose,
                    phase="insert",
                    retry_index=retry_index,
                    z_offset=z_offset,
                    xy_bias=xy_bias,
                )
            except TransformException as ex:
                 self.get_logger().warn(f"TF lookup failed during insert: {ex}")
            
            z_offset -= self._insert_step_m
            self.sleep_for(self._control_dt_s)

        return True, "completed_insert_path"

    def _stabilize(
        self,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        port_transform: Transform,
        xy_bias: tuple[float, float],
        retry_index: int,
    ) -> None:
        steps = int(self._stabilize_time_s / self._control_dt_s)
        final_z = self._insert_min_z_offset_m
        for _ in range(steps):
            obs = get_observation()
            try:
                pose = self.calc_gripper_pose(
                    port_transform=port_transform,
                    xy_bias=xy_bias,
                    slerp_fraction=1.0,
                    position_fraction=1.0,
                    z_offset=final_z,
                    reset_xy_integrator=False,
                )
                self._command_pose_and_record(
                    move_robot=move_robot,
                    obs=obs,
                    pose=pose,
                    phase="stabilize",
                    retry_index=retry_index,
                    z_offset=final_z,
                    xy_bias=xy_bias,
                )
            except TransformException as ex:
                self.get_logger().warn(f"TF lookup failed during stabilize: {ex}")
            self.sleep_for(self._control_dt_s)
    
    def insert_cable(self, task: Task, get_observation: GetObservationCallback, move_robot: MoveRobotCallback, send_feedback: SendFeedbackCallback,) -> bool:
        self.get_logger().info(f"CheatCodeExpert.insert_cable() task: {task}")
        self._task = task

        port_frame = f"task_board/{task.target_module_name}/{task.port_name}_link"
        cable_tip_frame = f"{task.cable_name}/{task.plug_name}_link"

        intentional_failure = self._rng.random() < self._failure_rate
        initial_xy_bias = (
            self._random_xy_bias(self._failure_offset_m)
            if intentional_failure
            else (0.0, 0.0)
        )

        self._start_episode(task=task, intentional_failure=intentional_failure)

        try:
            for frame in [port_frame, cable_tip_frame]:
                if not self._wait_for_tf("base_link", frame):
                    self._finish_episode(False, 0, f"missing_tf:{frame}")
                    return False
            try:
                port_tf_stamped = self._lookup_transform("base_link", port_frame)
            except TransformException as ex:
                self.get_logger().error(f"Could not look up port transform: {ex}")
                self._finish_episode(False, 0, "port_tf_lookup_failed")
                return False
            
            port_transform = port_tf_stamped.transform
            
            send_feedback("approaching")
            self._approach(
                get_observation=get_observation,
                move_robot=move_robot,
                port_transform=port_transform,
                hover_z_offset=self._hover_z_offset_m,
            )

            retry_index = 0
            current_xy_bias = initial_xy_bias

            while retry_index <= self._max_retries:
                send_feedback(f"aligning_retry_{retry_index}")
                self._align(
                    get_observation=get_observation,
                    move_robot=move_robot,
                    port_transform=port_transform,
                    xy_bias=current_xy_bias,
                    retry_index=retry_index,
                )

                send_feedback(f"inserting_retry_{retry_index}")
                success, reason = self._insert_attempt(
                    get_observation=get_observation,
                    move_robot=move_robot,
                    port_transform=port_transform,
                    xy_bias=current_xy_bias,
                    retry_index=retry_index,
                )

                if success:
                    send_feedback("stabilizing")
                    self._stabilize(
                        get_observation=get_observation,
                        move_robot=move_robot,
                        port_transform=port_transform,
                        xy_bias=current_xy_bias,
                        retry_index=retry_index
                    )
                    self.get_logger().info(
                        f"CheatCodeExpert succeeded after {retry_index} retries"
                    )
                    self._finish_episode(True, retry_index, reason)
                    return True
                
                if retry_index >= self._max_retries:
                    self.get_logger().warn(
                        f"CheatCodeExpert exhausted retries, last_reason={reason}"
                    )
                    self._finish_episode(False, retry_index, reason)
                    return False

                send_feedback(f"backoff_retry_{retry_index}")
                self._retract(
                    get_observation=get_observation,
                    move_robot=move_robot,
                    retry_index=retry_index
                )

                retry_index += 1
                current_xy_bias = self._random_xy_bias(self._retry_jitter_m)

            self._finish_episode(False, self._max_retries, "unexpected_fallthrough")
            return False

        except Exception as ex:
            self.get_logger().error(f"CheatCodeExpert exception: {ex}")
            self._finish_episode(False, 0, f"exception:{type(ex).__name__}")
            return False
