"""Connects to the Step-Scope insole over TCP and publishes its readings."""
import re
import socket

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32MultiArray

# 2023 firmware format (no line breaks between readings):
#   "Connection Successful, FSR readings = [a,b,c,d,e] imu 1 value = X imu 2 value = Y"
# A reading counts as complete only when a non-digit follows the last number.
READING = re.compile(
    r"FSR readings\s*=\s*\[([^\]]*)\]\s*imu 1 value\s*=\s*(-?\d+(?:\.\d+)?)"
    r"\s*imu 2 value\s*=\s*(-?\d+(?:\.\d+)?)(?=[^\d.])"
)


class InsoleDriver(Node):
    def __init__(self):
        super().__init__('insole_driver')
        self.host = self.declare_parameter('host', '172.20.10.2').value
        self.port = self.declare_parameter('port', 5055).value
        self.pub_fsr = self.create_publisher(Float32MultiArray, '~/fsr', 10)
        self.pub_imu = self.create_publisher(Float32MultiArray, '~/imu_angles', 10)
        self.pub_connected = self.create_publisher(Bool, '~/connected', 10)
        self.sock = None
        self.buffer = ''
        self.create_timer(0.005, self.read_socket)   # check for data every 5 ms
        self.create_timer(1.0, self.keep_connected)  # (re)connect once a second

    def keep_connected(self):
        self.pub_connected.publish(Bool(data=self.sock is not None))
        if self.sock is not None:
            return
        try:
            sock = socket.create_connection((self.host, self.port), timeout=0.5)
            sock.setblocking(False)
            self.sock, self.buffer = sock, ''
            self.get_logger().info(f'connected to {self.host}:{self.port}')
        except OSError as err:
            self.get_logger().warning(f'cannot reach {self.host}:{self.port} ({err})',
                                      throttle_duration_sec=5.0)

    def disconnect(self, reason):
        self.get_logger().warning(f'disconnected: {reason}')
        self.sock.close()
        self.sock = None

    def read_socket(self):
        if self.sock is None:
            return
        try:
            data = self.sock.recv(4096)
        except BlockingIOError:
            return  # no new data yet
        except OSError as err:
            return self.disconnect(err)
        if not data:
            return self.disconnect('insole closed the connection')

        self.buffer += data.decode(errors='replace')
        end = 0
        for match in READING.finditer(self.buffer):
            fsr = [float(v) for v in match.group(1).split(',')]
            if len(fsr) == 5:
                self.pub_fsr.publish(Float32MultiArray(data=fsr))
                self.pub_imu.publish(Float32MultiArray(
                    data=[float(match.group(2)), float(match.group(3))]))
            end = match.end()
        self.buffer = self.buffer[end:][-4096:]  # keep only the unfinished part


def main():
    rclpy.init()
    node = InsoleDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
