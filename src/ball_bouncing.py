"""Couple the existing ball tracker and moving-surface impacts to Stewart IK."""

from math import atan2

import numpy as np
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker

from utils.TransformHelpers import T_from_Rp, Transform_from_T, crossmat

if __package__:
    from .euler_trajectory import EulerSimulation
    from .kin import StewartChains
    from .physics import BallSimulation
    from .trajectory import TrajectoryNode, main as run_node
else:
    from euler_trajectory import EulerSimulation
    from kin import StewartChains
    from physics import BallSimulation
    from trajectory import TrajectoryNode, main as run_node


# Center of the top face of meshes/TOP1.stl, in the TOP1 link frame.
PADDLE_OFFSET = np.array([-0.0422, 0.1952, 0.0233])
PADDLE_RADIUS = 0.24  # usable inscribed footprint in meters
HORIZONTAL_TRACKING_RADIUS = 0.14  # m from the nominal paddle center


class BallPlatform(EulerSimulation):
    def __init__(self, model):
        super().__init__(model)
        self.paddle_center = self.paddle_pose(self.center)[:3, 3].copy()

        # Find the midpoints of level, fixed-XY workspace slices. Other
        # attainable heights and headings depend on the commanded tilt.
        sliders = (model.slider_lower + model.slider_upper) / 2
        z = self.paddle_center[2]
        seed = model.ikin(self.level_pose(z, 0.0), sliders)
        heights = [
            self.workspace_edge(lambda h: self.level_pose(h, 0.0), z, direction * 0.025, 0.3, seed)
            for direction in (-1, 1)
        ]
        self.paddle_center[2] = sum(heights) / 2
        z = self.paddle_center[2]
        seed = model.ikin(self.level_pose(z, 0.0), *seed)
        headings = [
            self.workspace_edge(lambda yaw: self.level_pose(z, yaw), 0.0,
                                direction * np.deg2rad(10), np.pi, seed)
            for direction in (-1, 1)
        ]
        self.yaw_center = sum(headings) / 2
        self.height_range = tuple(heights)
        self.yaw_range = tuple(headings)
        self.roll_pitch = (0.0, 0.0)
        self.horizontal_target = self.paddle_center[:2].copy()

    def initial_pose(self):
        return self.center

    @staticmethod
    def paddle_pose(top):
        pose = top.copy()
        pose[:3, 3] += top[:3, :3] @ PADDLE_OFFSET
        return pose

    def level_pose(self, height, yaw):
        R = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix()
        p = np.r_[self.paddle_center[:2], height] - R @ PADDLE_OFFSET
        return T_from_Rp(R, p)

    def workspace_edge(self, pose_at, start, increment, max_travel, seed):
        inside = start
        steps = int(np.ceil(max_travel / abs(increment)))
        for step in range(1, steps + 1):
            outside = start + np.copysign(min(step * abs(increment), max_travel), increment)
            try:
                seed = self.model.ikin(pose_at(outside), *seed)
            except ValueError:
                break
            inside = outside
        else:
            return inside

        for _ in range(9):
            candidate = (inside + outside) / 2
            try:
                seed = self.model.ikin(pose_at(candidate), *seed)
            except ValueError:
                outside = candidate
            else:
                inside = candidate
        return inside

    def platform_tasks(self, top, J_top):
        R = top[:3, :3]
        roll, pitch = self.roll_pitch
        R_target = Rotation.from_euler("XY", [roll, pitch]).as_matrix()
        normal = R[:, 2]
        target_normal = R_target[:, 2]
        axis = np.cross(normal, target_normal)
        sine = np.linalg.norm(axis)
        tilt_error = axis
        if sine > 1e-10:
            tilt_error = axis * (atan2(sine, normal @ target_normal) / sine)
        tilt_axes = R[:, :2].T

        paddle = self.paddle_pose(top)
        target_center = np.r_[self.horizontal_target, self.paddle_center[2]]
        position_error = target_center - paddle[:3, 3]
        J_paddle = J_top[:3] - crossmat(R @ PADDLE_OFFSET) @ J_top[3:]

        # Heading is the azimuth of the platform x-axis in base_link.
        heading_axis = R[:, 0]
        x, y = heading_axis[:2]
        yaw = atan2(y, x)
        yaw_error = (self.yaw_center - yaw + np.pi) % (2 * np.pi) - np.pi
        heading_gradient = np.array([-y, x, 0.0]) / (x*x + y*y)
        J_yaw = np.cross(heading_axis, heading_gradient) @ J_top[3:]

        desired = T_from_Rp(R_target, target_center - R_target @ PADDLE_OFFSET)
        # Express the height row in units comparable to the heading row.
        centering_error = np.array([position_error[2] / self.length, yaw_error])
        return desired, position_error, tilt_error, (
            ("Paddle tilt", tilt_axes @ J_top[3:], self.tracking_gain * (tilt_axes @ tilt_error)),
            ("Paddle horizontal position", J_paddle[:2], self.tracking_gain * position_error[:2]),
            ("Paddle height and yaw", np.vstack((J_paddle[2] / self.length, J_yaw)),
             self.tracking_gain * centering_error),
        )


class BallBounceSimulation:
    def __init__(self, model):
        self.platform = BallPlatform(model)
        self.ball = BallSimulation(
            center=self.platform.paddle_center[:2], ball_radius=0.025,
            paddle_size=(2 * PADDLE_RADIUS, 2 * PADDLE_RADIUS, 0.0),
            spawn_height=self.platform.paddle_center[2] + 0.25,
            spawn_fraction=1.2, epsilon=0.025, spawn_speed_range=(0.08, 0.24),
        )
        self.substeps = round(self.platform.dt / self.ball.dt)
        if not np.isclose(self.platform.dt, self.substeps * self.ball.dt):
            raise ValueError("The platform timestep must be a multiple of the ball timestep")
        self.impacts = 0

    def advance(self):
        # Keep the target within the paddle's horizontal travel as the
        # ball can travel beyond reach between impacts.
        center = self.platform.paddle_center[:2]
        offset = np.array([self.ball.x, self.ball.y]) - center
        distance = np.linalg.norm(offset)
        if distance > HORIZONTAL_TRACKING_RADIUS:
            offset *= HORIZONTAL_TRACKING_RADIUS / distance
        self.platform.horizontal_target[:] = center + offset
        sample = self.platform.step()
        start = self.platform.paddle_pose(sample.actual)
        p, R, _, _ = self.platform.model.basetopchain.fkin(self.platform.q[-6:])
        end = self.platform.paddle_pose(T_from_Rp(R, p))
        shift = end[:3, 3] - start[:3, 3]
        rotation = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
        linear = shift / self.platform.dt
        angular = rotation / self.platform.dt

        def paddle_at(fraction):
            R = Rotation.from_rotvec(fraction * rotation).as_matrix() @ start[:3, :3]
            return R, start[:3, 3] + fraction * shift

        for i in range(self.substeps):
            self.platform.roll_pitch = self.ball.paddle_command()
            self.advance_ball(paddle_at, i, linear, angular)
            self.ball.check_ground()
            self.ball.check_success()
        return sample

    def advance_ball(self, paddle_at, i, linear, angular):
        ball = self.ball
        p0 = np.array([ball.x, ball.y, ball.z])
        v0 = np.array([ball.vx, ball.vy, ball.vz])
        ball.move_ball()
        p1 = np.array([ball.x, ball.y, ball.z])
        R0, c0 = paddle_at(i / self.substeps)
        R1, c1 = paddle_at((i + 1) / self.substeps)
        gap0 = R0[:, 2] @ (p0 - c0) - ball.ball_radius
        gap1 = R1[:, 2] @ (p1 - c1) - ball.ball_radius
        if ball.ball_in_contact_prev:
            local = R1.T @ (p1 - c1)
            if gap1 <= 0.0 and np.linalg.norm(local[:2]) <= PADDLE_RADIUS:
                # Maintain frictionless support, including motion of the plate.
                normal = R1[:, 2]
                offset = R1[:, :2] @ local[:2]
                velocity = np.array([ball.vx, ball.vy, ball.vz])
                relative = (velocity - linear - np.cross(angular, offset)) @ normal
                ball.x, ball.y, ball.z = p1 - gap1 * normal
                ball.vx, ball.vy, ball.vz = velocity - min(relative, 0.0) * normal
                return
            ball.ball_in_contact_prev = False
        if not gap0 >= 0.0 > gap1:
            return

        fraction = gap0 / (gap0 - gap1)
        R, center = paddle_at((i + fraction) / self.substeps)
        normal = R[:, 2]
        impact = p0 + fraction * (p1 - p0)
        local = R.T @ (impact - center)
        if np.linalg.norm(local[:2]) > PADDLE_RADIUS:
            return
        offset = R[:, :2] @ local[:2]
        gravity = np.array([0.0, 0.0, -ball.g])
        incoming = v0 + fraction * ball.dt * gravity
        relative_normal = (incoming - linear - np.cross(angular, offset)) @ normal
        if relative_normal >= 0.0:
            return

        rebound_speed = -ball.restitution * relative_normal
        if rebound_speed <= 2 * ball.g * ball.dt:
            rebound_speed = 0.0
            ball.ball_in_contact_prev = True
        outgoing = incoming + (rebound_speed - relative_normal) * normal
        remaining = (1 - fraction) * ball.dt
        ball.x, ball.y, ball.z = center + offset + ball.ball_radius * normal + remaining * outgoing
        ball.vx, ball.vy, ball.vz = outgoing + remaining * gravity
        self.impacts += 1


class BallBounceNode(TrajectoryNode):
    def start(self):
        self.simulation = BallBounceSimulation(StewartChains(self))
        self.jointnames = self.simulation.platform.joint_names
        self.ball_publisher = self.create_publisher(Marker, "/ball", 10)
        self.static_tf = StaticTransformBroadcaster(self)
        fixed = TransformStamped()
        fixed.header.stamp = self.get_clock().now().to_msg()
        fixed.header.frame_id = "TOP1"
        fixed.child_frame_id = "paddle"
        fixed.transform = Transform_from_T(T_from_Rp(np.eye(3), PADDLE_OFFSET))
        self.static_tf.sendTransform(fixed)
        self.timer = self.create_timer(self.simulation.platform.dt, self.update)

    def update(self):
        stamp = self.get_clock().now().to_msg()
        # The platform sample and marker both describe the start of this tick.
        marker = self.simulation.ball.marker(stamp, "base_link")
        sample = self.simulation.advance()
        self.publish_sample(sample, stamp=stamp)
        self.ball_publisher.publish(marker)


def main(args=None):
    run_node(args, node_type=BallBounceNode)


if __name__ == "__main__":
    main()
