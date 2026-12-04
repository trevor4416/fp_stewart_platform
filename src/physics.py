import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker
from tf2_ros import Buffer, TransformListener
import numpy as np
from sensor_msgs.msg import JointState
from utils.TransformHelpers import *


class BallSimulation:
    def __init__(
        self, *, center=(0.0, 0.0), ball_radius=0.1,
        paddle_size=(2.0, 2.0, 0.1), spawn_height=1.5,
        spawn_fraction=0.9, epsilon=0.1, spawn_speed_range=None,
    ):
        self.center = np.asarray(center, dtype=float)
        self.spawn_height = spawn_height
        self.spawn_fraction = spawn_fraction
        self.spawn_speed_range = spawn_speed_range

        # RNG
        self.rng = np.random.default_rng(seed=3)

        # URDF params
        self.ball_radius = ball_radius
        self.paddle_x_size, self.paddle_y_size, self.paddle_z_size = paddle_size

        # Control params
        self.Kp = 0.3
        self.Kd = 0.3
        self.Kp_theta = 3

        self.theta1 = 0.0
        self.theta2 = 0.0

        self.x_des = 0.0
        self.y_des = 0.0

        self.g = 9.8
        self.restitution = 0.9
        self.dt = 0.001
        self.ball_in_contact_prev = False

        self.epsilon = epsilon
        self.success_time = 3.0
        self.success_timer = 0.0
        self.success_display_time = 2.0
        self.success_display_timer = 0.0
        self.successful = False
        self.reset_ball()

    def reset_ball(self):
        half_width = self.spawn_fraction * np.array([self.paddle_x_size, self.paddle_y_size]) / 2
        self.x, self.y = self.center + self.rng.uniform(-half_width, half_width)
        self.z = self.spawn_height
        self.vx = self.vy = self.vz = 0.0
        if self.spawn_speed_range is not None:
            speed = self.rng.uniform(*self.spawn_speed_range)
            heading = self.rng.uniform(0.0, 2 * np.pi)
            self.vx = speed * np.cos(heading)
            self.vy = speed * np.sin(heading)
        self.ball_in_contact_prev = False
        self.success_timer = self.success_display_timer = 0.0
        self.successful = False

    def paddle_command(self):
        # Assume robot detects the ball location with some sensor noise
        x_noised = self.x - self.center[0] + self.rng.normal(loc=0.0, scale=0.1)
        y_noised = self.y - self.center[1] + self.rng.normal(loc=0.0, scale=0.1)

        vx_noised = self.vx + self.rng.normal(loc=0.0, scale=0.1)
        vy_noised = self.vy + self.rng.normal(loc=0.0, scale=0.1)

        # RotX controls y (when y > 0 -> theta1_des > 0)
        theta1_des = self.Kp * (self.y_des - y_noised) + self.Kd * (0 - vy_noised)
        theta1_des = np.clip(-theta1_des, -np.radians(15), np.radians(15))

        theta1_dot = self.Kp_theta * (theta1_des - self.theta1)
        self.theta1 += theta1_dot * self.dt

        # RotY controls x (when x > 0 -> theta2_des < 0)
        theta2_des = self.Kp * (self.x_des - x_noised) + self.Kd * (0 - vx_noised)
        theta2_des = np.clip(theta2_des, -np.radians(15), np.radians(15))

        theta2_dot = self.Kp_theta * (theta2_des - self.theta2)
        self.theta2 += theta2_dot * self.dt

        return self.theta1, self.theta2

    def move_ball(self):
        # Update velocity
        self.vz -= self.g * self.dt

        # Update position
        self.x += self.vx * self.dt
        self.y += self.vy * self.dt
        self.z += self.vz * self.dt

    def check_ground(self):
        if self.z < self.ball_radius:
            self.reset_ball()

    def check_success(self):
        if not self.successful:
            dist = np.hypot(self.x - self.center[0], self.y - self.center[1])
            if dist < self.epsilon:
                self.success_timer += self.dt
            else:
                self.success_timer = 0.0

            if self.success_timer > self.success_time:
                self.successful = True

        else:
            self.success_display_timer += self.dt

            if self.success_display_timer > self.success_display_time:
                self.reset_ball()

    def marker(self, stamp, frame_id):

        marker = Marker()

        marker.header.frame_id = frame_id
        marker.header.stamp = stamp

        marker.ns = "ball"
        marker.id = 0

        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        # Ball position
        marker.pose.position.x = self.x
        marker.pose.position.y = self.y
        marker.pose.position.z = self.z
        marker.pose.orientation.w = 1.0

        # Ball diameter
        marker.scale.x = 2 * self.ball_radius
        marker.scale.y = 2 * self.ball_radius
        marker.scale.z = 2 * self.ball_radius

        # Ball color
        dist = np.hypot(self.x - self.center[0], self.y - self.center[1])
        if self.successful:  # Green if successful
            marker.color.r = 0.0
            marker.color.g = 1.0
        elif (
            dist < self.epsilon
        ):  # Yellow if currently in goal position, but not yet successful
            marker.color.r = 1.0
            marker.color.g = 1.0
        else:  # Red if not near goal position
            marker.color.r = 1.0
            marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        return marker

class BallTrajectory(Node, BallSimulation):
    def __init__(self):
        Node.__init__(self, "ball_trajectory")
        BallSimulation.__init__(self)
        self.t = -self.dt
        self.now = self.get_clock().now()
        self.T_world_paddle_prev = None
        self.T_world_paddle_curr = None
        self.T_time_prev = None
        self.T_time_curr = None
        self.T_dt = None
        self.v_paddle = np.zeros(3)
        self.w_paddle = np.zeros(3)
        self.ball_publisher = self.create_publisher(Marker, "/ball", 10)
        self.joint_publisher = self.create_publisher(JointState, "/joint_states", 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(self.dt, self.update)

    def move_paddle(self):
        self.paddle_command()
        joint_state = JointState()
        joint_state.header.stamp = self.now.to_msg()
        joint_state.header.frame_id = "world"
        joint_state.name = ["theta1", "theta2"]
        joint_state.position = [self.theta1, self.theta2]
        self.joint_publisher.publish(joint_state)

    def check_paddle_collision(self):

        ### TRANSFORM EXTRAPOLATION
        try:
            transform = self.tf_buffer.lookup_transform(
                "world", "paddle", rclpy.time.Time()
            )
        except Exception:
            return

        # Get newest available transform data
        T_time_new = rclpy.time.Time.from_msg(transform.header.stamp)
        T_paddle_world_new = T_from_Transform(transform.transform)

        # If this is the first transform, initialize everything
        if self.T_time_curr is None:
            self.T_world_paddle_prev = T_paddle_world_new
            self.T_world_paddle_curr = T_paddle_world_new

            self.T_time_prev = T_time_new - rclpy.duration.Duration(seconds=0.05)
            self.T_time_curr = T_time_new

            self.T_dt = (self.T_time_curr - self.T_time_prev).nanoseconds * 1e-9

        # If the new transforn time is not the same as curr time, a new transform has been published
        T_new_flag = (
            T_time_new != self.T_time_curr
        )  # Boolean flag telling us we need to update things with the newly available data

        # Update stored transforms & times
        if T_new_flag:
            self.T_world_paddle_prev = self.T_world_paddle_curr
            self.T_world_paddle_curr = T_paddle_world_new

            self.T_time_prev = self.T_time_curr
            self.T_time_curr = T_time_new

            self.T_dt = (self.T_time_curr - self.T_time_prev).nanoseconds * 1e-9

        # Define the p, R used for extrapolation
        p_world_paddle_curr = self.T_world_paddle_curr[:3, 3]
        R_world_paddle_curr = self.T_world_paddle_curr[:3, :3]

        p_world_paddle_prev = self.T_world_paddle_prev[:3, 3]
        R_world_paddle_prev = self.T_world_paddle_prev[:3, :3]

        # Update stored velocities
        if T_new_flag:
            self.v_paddle = vinter(
                p_world_paddle_prev, p_world_paddle_curr, 1 / self.T_dt
            )
            self.w_paddle = winter(
                R_world_paddle_prev, R_world_paddle_curr, 1 / self.T_dt
            )

        # Extrapolate the current pose & velocity using the new time
        s_extrapolate = ((self.now - self.T_time_prev).nanoseconds * 1e-9) / self.T_dt
        p_world_paddle = pinter(p_world_paddle_prev, p_world_paddle_curr, s_extrapolate)
        R_world_paddle = Rinter(R_world_paddle_prev, R_world_paddle_curr, s_extrapolate)
        T_world_paddle = T_from_Rp(R_world_paddle, p_world_paddle)

        ### ACTUAL COLLISION CODE
        # Convert ball coords to paddle frame
        p_world_ball = np.array([self.x, self.y, self.z, 1])
        T_paddle_world = np.linalg.inv(T_world_paddle)
        p_paddle_ball = (T_paddle_world @ p_world_ball)[:3]

        # PADDLE FRAME: Check if ball is within paddle's xyz-dimensions
        ball_in_contact = (
            (abs(p_paddle_ball[0]) < self.ball_radius + 0.5 * self.paddle_x_size)
            and (abs(p_paddle_ball[1]) < self.ball_radius + 0.5 * self.paddle_y_size)
            and (abs(p_paddle_ball[2]) < self.ball_radius + 0.5 * self.paddle_z_size)
        )

        # If ball is not in contact, we store that we are not mid-collision, and exit collision handling
        if not ball_in_contact:
            self.ball_in_contact_prev = False
            return

        # If ball is in contact, we check if we have already handled this collision to avoid double-dipping
        if self.ball_in_contact_prev:
            return

        # If we made it here, the has transitioned from out of contact to in contact -> a NEW collision has occurred !!!
        self.ball_in_contact_prev = True  # Register the new collision

        # WORLD FRAME: Handle collision
        z = np.array([0, 0, 1])
        n = R_world_paddle @ z  # Paddle's z-axis in world frame

        p_paddle_contact = np.array(
            [p_paddle_ball[0], p_paddle_ball[1], 0.5 * self.paddle_z_size]
        )  # Ball hits paddle at height of 0.5*paddle_thickness in paddle frame
        r_world_contact = (
            R_world_paddle @ p_paddle_contact
        )  # r from paddle origin to point of ball contact

        v_ball = np.array([self.vx, self.vy, self.vz])
        u_paddle = self.v_paddle + np.cross(self.w_paddle, r_world_contact)

        v_perp = np.dot(v_ball, n) * n
        u_perp = np.dot(u_paddle, n) * n

        if np.dot(v_ball - u_paddle, n) < 0:
            v_ball = v_ball - (1 + self.restitution) * (v_perp - u_perp)
            self.vx, self.vy, self.vz = v_ball

    def update(self):
        self.t = self.t + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        # Update & publish paddle position
        self.move_paddle()

        # Update ball position
        self.move_ball()
        self.check_ground()

        # Check if ball hit paddle
        self.check_paddle_collision()

        # Check if ball has successfully been controlled
        self.check_success()

        # Publish ball position
        self.ball_publisher.publish(self.marker(self.now.to_msg(), "world"))


def main(args=None):

    rclpy.init(args=args)

    node = BallTrajectory()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
