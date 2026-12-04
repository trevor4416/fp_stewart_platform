"""Integrate Stewart kinematics with closure, tilt, and position priorities.

Follow a repeating circle with a pitch oscillation using the shared ROS
publishers and URDF assembly offsets. After initialization, each step uses
serial-chain FK and joint velocities.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from utils.TransformHelpers import T_from_Rp, crossmat

if __package__:
    from .kin import JointType, StewartChains
    from .trajectory import Sample, TrajectoryNode, main as run_node
else:
    from kin import JointType, StewartChains
    from trajectory import Sample, TrajectoryNode, main as run_node


def desired_motion(t, period, center):
    """Return the pose and base-frame twist along one repeating orbit."""
    phase_rate = 2 * np.pi / period
    phase = phase_rate * (t % period)
    radius = 0.024  # m
    pitch = np.deg2rad(6)
    c, s = np.cos(phase), np.sin(phase)
    p = center[:3, 3] + radius * np.array([c, s, 0.0])
    R = Rotation.from_rotvec([0.0, pitch * s, 0.0]).as_matrix() @ center[:3, :3]
    v = radius * phase_rate * np.array([-s, c, 0.0])
    w = np.array([0.0, pitch * phase_rate * c, 0.0])
    return T_from_Rp(R, p), np.r_[v, w]


class EulerSimulation:
    def __init__(self, model, dt=0.01, duration=6.0):
        self.model = model
        self.dt = dt
        self.period = duration
        self.closure_gain = 20.0  # 1/s
        self.tracking_gain = 8.0  # 1/s
        if dt <= 0 or duration <= 0 or dt * self.closure_gain >= 2:
            raise ValueError("Use a positive period and a timestep below 0.1 s")

        leg_joints = [
            [step for step in chain.chain if step.dof is not None]
            for chain in model.legchains
        ]
        joints = [step for leg in leg_joints for step in leg]
        self.joint_names = [step.name for step in joints]
        self.lower = np.array([step.lower for step in joints])
        self.upper = np.array([step.upper for step in joints])
        self.length = model.orientation_weight
        # Normalize both slider rates and task-space linear velocities by L.
        slider_mask = np.array([step.type == JointType.LINEAR for step in joints])
        self.joint_scale = np.where(slider_mask, self.length, 1.0)
        self.task_scale = np.array([1 / self.length] * 3 + [1.0] * 3)

        sliders = (model.slider_lower + model.slider_upper) / 2
        self.center, angles = model.fkin(sliders)
        first_pose, _ = desired_motion(0.0, duration, self.center)
        self.vertical = first_pose[:3, 2].copy()
        self.tilt_axes = first_pose[:3, :2].T.copy()
        sliders, angles = model.ikin(first_pose, sliders, angles)
        self.q = np.empty(len(joints))
        self.q[slider_mask] = sliders
        self.q[~slider_mask] = angles.ravel()
        self.t = 0.0
        self.index = 0
        self.max_closure_error = np.zeros(2)
        self.max_tracking_error = np.zeros(2)

    def closure_kinematics(self, q):
        """Return TOP1 pose and Jacobian, and the five loop errors and Jacobian."""
        leg_q = q.reshape(6, 6)
        p_top, R_top, Jv_top, Jw_top = self.model.basetopchain.fkin(leg_q[5])
        top = T_from_Rp(R_top, p_top)
        J_top = np.zeros((6, 36))
        J_top[:, 30:] = np.vstack((Jv_top, Jw_top))
        error = np.empty((5, 6))
        J_close = np.zeros((30, 36))

        for i, chain in enumerate(self.model.legchains[:5]):
            p_leg, R_leg, Jv_leg, Jw_leg = chain.fkin(leg_q[i])
            target = top @ self.model.As[i]
            p_target, R_target = target[:3, 3], target[:3, :3]
            phi = Rotation.from_matrix(R_target.T @ R_leg).as_rotvec()
            error[i, :3] = p_leg - p_target
            error[i, 3:] = phi

            # Differentiate the rotation vector using the inverse SO(3)
            # left Jacobian. Relative angular velocity is in the target frame.
            angle = np.linalg.norm(phi)
            hat = crossmat(phi)
            coefficient = 1 / 12
            if angle > 1e-3:
                half = angle / 2
                coefficient = (1 - half / np.tan(half)) / angle**2
            log_rate = (np.eye(3) - 0.5 * hat + coefficient * (hat @ hat)) @ R_target.T

            rows = slice(6 * i, 6 * (i + 1))
            J_close[rows, rows] = np.vstack((Jv_leg, log_rate @ Jw_leg))
            # Shift the TOP1 linear velocity to the actual mating point.
            Jv_target = Jv_top - crossmat(p_target - p_top) @ Jw_top
            J_close[rows, 30:] = -np.vstack((Jv_target, log_rate @ Jw_top))

        return top, J_top, error, J_close

    def tilt_error(self, actual_R, desired_R):
        """Return the shortest tilt correction about the fixed horizontal axes."""
        # The initial vertical expressed in the platform frame stays the
        # same under any rotation about that fixed axis in the base frame.
        actual_vertical = actual_R.T @ self.vertical
        desired_vertical = desired_R.T @ self.vertical
        axis = np.cross(desired_vertical, actual_vertical)
        sine = np.linalg.norm(axis)
        cosine = np.dot(desired_vertical, actual_vertical)
        if sine < 1e-10:
            if cosine < 0.0:
                raise ValueError("Tilt correction is ambiguous at 180 degrees")
            return actual_R @ axis
        return actual_R @ (axis * (np.arctan2(sine, cosine) / sine))

    def step(self):
        """Return the current ROS sample and advance by one Euler step."""
        top, J_top, closure_error, J_close = self.closure_kinematics(self.q)
        desired, desired_twist = desired_motion(self.t, self.period, self.center)
        position_error = desired[:3, 3] - top[:3, 3]
        actual_R, desired_R = top[:3, :3], desired[:3, :3]
        tilt_error = self.tilt_error(actual_R, desired_R)
        # Express the reference tilt rate at the platform's current heading.
        tilt_feedforward = actual_R @ (desired_R.T @ desired_twist[3:])
        tilt_command = self.tilt_axes @ (tilt_feedforward + self.tracking_gain * tilt_error)
        position_command = desired_twist[:3] + self.tracking_gain * position_error

        # One SVD gives both the primary correction and its exact null space.
        closure_scale = np.tile(self.task_scale, 5)
        J_primary = closure_scale[:, None] * J_close * self.joint_scale
        U, singular_values, Vt = np.linalg.svd(J_primary, full_matrices=True)
        rank = singular_values.size
        if singular_values[-1] <= 1e-9 * singular_values[0]:
            raise ValueError("Loop-closure Jacobian lost rank")
        closure_command = -self.closure_gain * closure_scale * closure_error.ravel()
        primary_rate = Vt[:rank].T @ ((U.T @ closure_command) / singular_values)
        Z = Vt[rank:].T

        # Tilt uses two of the six directions left after closure. Its
        # minimum-norm solution leaves four directions for position.
        J_tilt = (self.tilt_axes @ J_top[3:]) * self.joint_scale
        U, tilt_values, Vt = np.linalg.svd(J_tilt @ Z, full_matrices=True)
        if tilt_values[-1] <= 1e-9 * tilt_values[0]:
            raise ValueError("Platform tilt Jacobian lost rank")
        tilt_target = tilt_command - J_tilt @ primary_rate
        tilt_rate = Vt[:2].T @ ((U.T @ tilt_target) / tilt_values)
        rate_after_tilt = primary_rate + Z @ tilt_rate
        Z_after_tilt = Z @ Vt[2:].T

        J_position = J_top[:3] * self.joint_scale
        position_target = position_command - J_position @ rate_after_tilt
        position_rate, _, position_rank, position_values = np.linalg.lstsq(
            J_position @ Z_after_tilt, position_target, rcond=1e-9,
        )
        if position_rank < 3:
            raise ValueError("Platform position Jacobian lost rank")
        qdot = self.joint_scale * (rate_after_tilt + Z_after_tilt @ position_rate)

        # Show the desired tilt at the current heading in the reference TF.
        desired[:3, :3] = Rotation.from_rotvec(tilt_error).as_matrix() @ actual_R
        sample = Sample(
            desired, top, J_top @ qdot, self.q, qdot,
            float(max(tilt_values[0] / tilt_values[-1], position_values[0] / position_values[-1])),
        )
        closure = np.linalg.norm(closure_error.reshape(5, 2, 3), axis=2).max(axis=0)
        self.max_closure_error = np.maximum(self.max_closure_error, closure)
        tracking = [np.linalg.norm(position_error), np.linalg.norm(tilt_error)]
        self.max_tracking_error = np.maximum(self.max_tracking_error, tracking)

        q_next = self.q + self.dt * qdot
        outside = np.flatnonzero(
            ~np.isfinite(q_next) | (q_next < self.lower) | (q_next > self.upper)
        )
        if outside.size:
            raise ValueError(f"Euler step would exceed a joint limit at {self.joint_names[outside[0]]}")
        self.q = q_next
        self.index += 1
        self.t = self.index * self.dt
        return sample


class EulerTrajectoryNode(TrajectoryNode):
    def start(self):
        self.simulation = EulerSimulation(StewartChains(self))
        self.jointnames = self.simulation.joint_names
        self.timer = self.create_timer(self.simulation.dt, self.update)
        self.get_logger().info(
            f"Repeating a {self.simulation.period:g} s orbit at {1/self.simulation.dt:g} Hz"
        )

    def update(self):
        sim = self.simulation
        t = sim.t
        try:
            sample = sim.step()
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.timer.cancel()
            raise RuntimeError(f"Euler trajectory failed at t={t:.3f} s: {exc}") from exc
        self.publish_sample(sample)


def main(args=None):
    run_node(args, node_type=EulerTrajectoryNode)


if __name__ == "__main__":
    main()
