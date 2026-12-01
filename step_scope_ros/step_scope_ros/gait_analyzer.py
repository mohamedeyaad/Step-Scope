"""Centre of pressure, gait phase and knee angle from the insole topics."""
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, String

# FSR positions in pixels on the GUI's foot image (heel ... hallux), from the 2023 GUI
SENSOR_PX = [(42, 290), (66, 233), (88, 158), (25, 112), (28, 57)]
SWING_THRESHOLD = 400.0  # all sensors below this -> foot in the air
# CoP y (pixels; small = toes). Checked top to bottom: first match wins.
PHASE_BANDS = [(120, 'toe_off'), (160, 'heel_lift'), (190, 'midstance'), (210, 'foot_flat')]


def center_of_pressure(fsr):
    total = sum(fsr)
    if total <= 0:
        return None
    x = sum(px * v for (px, _), v in zip(SENSOR_PX, fsr)) / total
    y = sum(py * v for (_, py), v in zip(SENSOR_PX, fsr)) / total
    return x, y


def gait_phase(fsr, cop):
    if all(v < SWING_THRESHOLD for v in fsr) or cop is None:
        return 'swing'
    for limit, phase in PHASE_BANDS:
        if cop[1] < limit:
            return phase
    return 'initial_contact'


class GaitAnalyzer(Node):
    def __init__(self):
        super().__init__('gait_analyzer')
        self.pub_cop = self.create_publisher(Point, '~/cop_px', 10)
        self.pub_phase = self.create_publisher(String, '~/gait_phase', 10)
        self.pub_knee = self.create_publisher(Float32, '~/knee_angle_deg', 10)
        self.create_subscription(Float32MultiArray, '/insole_driver/fsr', self.on_fsr, 10)
        self.create_subscription(Float32MultiArray, '/insole_driver/imu_angles', self.on_imu, 10)

    def on_fsr(self, msg):
        fsr = list(msg.data)
        cop = center_of_pressure(fsr)
        if cop is not None:
            self.pub_cop.publish(Point(x=cop[0], y=cop[1]))
        self.pub_phase.publish(String(data=gait_phase(fsr, cop)))

    def on_imu(self, msg):
        shank, thigh = msg.data[0], msg.data[1]
        self.pub_knee.publish(Float32(data=abs(thigh - shank)))


def main():
    rclpy.init()
    node = GaitAnalyzer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
