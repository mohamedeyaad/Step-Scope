# Step-Scope

<div align="center">
  <img src="step_scope_ros/graphics/LOGO_color.png" alt="Step Scope Logo" width="300"/>
  <br>
 
  [![CI](https://github.com/mohamedeyaad/Step-Scope/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedeyaad/Step-Scope/actions/workflows/ci.yml)
  
  [![Watch the Demo](https://img.youtube.com/vi/HEZB3_pBwzg/0.jpg)](https://www.youtube.com/watch?v=HEZB3_pBwzg)
  
  *Click the image above to watch the project demo video.*
</div>

<p align="center">
  <img src="docs/demo.gif" alt="Step-Scope GUI replaying a recorded walk: plantar-pressure heat map and gait phase" width="640"/>
  <br><sub>Replay of a 2023 prototype recording (~10 Hz). Try it yourself: see <i>Try it without hardware</i>.</sub>
</p>
<!-- TODO(Mohamed): add the total parts cost, e.g. "about $__ in parts". -->

## 📋 Project Overview
Step Scope is a project developed as part of the Biomedical Engineering Course at the Faculty of Engineering, Ain Shams University. The main objective of this project is to design and develop a wireless, portable, and wearable system that utilizes inertial measurement units (IMUs) and force-sensitive resistors (FSRs) to monitor foot plantar pressure and gait in individuals with diabetic foot disease (DFD) or other neurological abnormalities affecting gait.

The prototype was tested on healthy subjects during the course project. In 2026 the software was ported from ROS 1 (Noetic, now end-of-life) to **ROS 2 Jazzy**.

<!-- TODO(Mohamed): only add patients/simulated patients back if you can show the data and the approval behind it. Credit teammates and supervisors here. -->

## ✨ Key Features
The system provides the following features:
- **Real-time visualization** of foot pressure using color coding (Heatmap).
- **Detection** of gait phases (Initial Contact, Foot Flat, Mid-Stance, Heel Lift, Toe Off, Swing).
- **Measurement** of spatiotemporal gait parameters (stride time, cadence, stance percentage) from heel-strike and toe-off events.
- **Analysis** of shank and thigh kinematics and knee angle using two IMUs.
- **Estimation** of the center of pressure (CoP).
- **Wireless Telemetry:** Data is transmitted wirelessly to a PC for visualization, analysis, and reporting.
- **Recording** of sessions with a participant ID, with raw vs. filtered plots after each recording.
- **Demo mode:** try the full system without hardware using a recorded walk (ROS 2 bag).
---

## ⚙️ Hardware Architecture

![Hardware Setup](Hardware.png)

The system is built around the **ESP8266 (NodeMCU)** microcontroller, which collects data from the sensor array and transmits it via TCP/IP to the ROS 2 backend.

### Components
* **Microcontroller:** NodeMCU v1.0 (ESP8266)
* **IMU:** 2x MPU6050 (Accelerometer & Gyroscope for Thigh and Shin)
* **Force Sensors:** 5x Force Sensitive Resistors (FSR) placed at key plantar pressure points (heel, midfoot, lateral forefoot, medial forefoot, hallux).
* **Multiplexer:** 8-channel Analog Multiplexer (to handle 5 FSRs on the single ESP8266 Analog Pin).
<!-- TODO(Mohamed): add the FSR divider resistor value and the battery you used. -->

### Pinout Configuration
| Component | NodeMCU Pin | GPIO | Description |
| :--- | :--- | :--- | :--- |
| **Multiplexer S0** | D7 | 13 | Channel Select Bit 0 |
| **Multiplexer S1** | D6 | 12 | Channel Select Bit 1 |
| **Multiplexer S2** | D5 | 14 | Channel Select Bit 2 |
| **Multiplexer Sig**| A0 | ADC | Analog Signal Input |
| **MPU6050 SDA** | D2 | 4 | I2C Data (both IMUs) |
| **MPU6050 SCL** | D1 | 5 | I2C Clock (both IMUs) |
| **Shank MPU6050 AD0** | GND | – | I2C address 0x68 |
| **Thigh MPU6050 AD0** | 3V3 | – | I2C address 0x69 |

---

## 💻 Software Architecture

The PC-side software is a **ROS 2** package (`step_scope_ros`) that modularizes data handling, processing, and visualization.

1.  **Insole Driver (`insole_driver`):** Establishes a TCP/IP socket connection with the ESP8266 and parses every reading.
    * Publishes `/insole_driver/fsr` (5 FSR readings), `/insole_driver/imu_angles` ([shank, thigh] in degrees) and `/insole_driver/connected`.
    * Parameters: `host` (insole IP) and `port` (default 5055).
2.  **Gait Analyzer (`gait_analyzer`):** Subscribes to the driver topics.
    * Publishes `/gait_analyzer/cop_px` (center of pressure), `/gait_analyzer/gait_phase` and `/gait_analyzer/knee_angle_deg`.
    * Detects heel strike and toe off and publishes `/gait_analyzer/gait_event`, `/gait_analyzer/stride_time_s`, `/gait_analyzer/cadence_steps_min` and `/gait_analyzer/stance_percent` (strides longer than 2.5 s count as a pause and are skipped).
3.  **Visualization Node (`gui`):** A **Tkinter**-based GUI that subscribes to the sensor topics.
    * Visualizes Heatmaps, Knee Angles, and Gait Phases in real-time using OpenCV and Matplotlib.
---

## 🖥️ Graphical User Interface (GUI)

The GUI allows for participant data entry, real-time monitoring, and data recording.

![GUI Screenshot](GUI.jpeg)

### Gait Phase Detection Example
Below is an example of the system detecting the "Mid Stance" phase during a live test.

![Mid Stance Example](Example%20-%20Mid%20Stance.jpeg)

---

## 🚀 Getting Started

### Prerequisites
* **OS:** Ubuntu 24.04
* **ROS Version:** ROS 2 Jazzy
* **Python:** Python 3.12
### Installation
1.  **Clone the repository into your ROS 2 workspace and build:**
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/mohamedeyaad/Step-Scope.git
cd ~/ros2_ws
rosdep install --from-paths src/Step-Scope --ignore-src -y
sudo apt install python3-pil.imagetk python3-xlsxwriter
colcon build --packages-select step_scope_ros
source install/setup.bash
```

2.  **Upload Firmware:**
    * Open `firmware/step_scope_firmware/step_scope_firmware.ino` in the Arduino IDE (install the **esp8266** board package and the **MPU6050_light** library).
    * Copy `secrets.example.h` to `secrets.h` in the same folder and enter your WiFi name and password (`secrets.h` is ignored by git).
    * Select **NodeMCU 1.0 (ESP-12E Module)** and upload. Keep the leg still for a few seconds after power-up while the IMUs calibrate.
    * Open the Serial Monitor at 115200 baud to see the insole's IP address.
### Running the System
1.  **Power on the Hardware:** Ensure the NodeMCU is powered and connected to the WiFi.
2.  **Launch the System:**
    Start the driver and gait analyzer with the insole's IP, then the GUI in a second terminal.
```bash
ros2 launch step_scope_ros step_scope.launch.py host:=<insole IP>
ros2 run step_scope_ros gui
```
3.  **Record a session (optional):**
```bash
ros2 bag record /insole_driver/fsr /insole_driver/imu_angles /insole_driver/connected
```

### 🎬 Try it without hardware
A short recorded walk from the 2023 prototype is included as a ROS 2 bag. No insole driver is needed: the bag plays the driver's topics. Run each command in its own terminal:
```bash
ros2 run step_scope_ros gait_analyzer
ros2 bag play ~/ros2_ws/src/Step-Scope/step_scope_ros/data/walk_2023_p01.mcap --loop
ros2 run step_scope_ros gui
```
*The recording runs at about 10 Hz and is shared with the participant's consent, without personal data. The midfoot sensor was not working in that session.*

---

## ⚠️ Limitations
* This is a **research and education prototype, not a medical device**. Do not use it for diagnosis or treatment decisions.
* FSR readings are **relative and uncalibrated**, not pressure in kPa.
* Gait phase detection uses a simple rule based on the CoP position and has **not been validated** against a reference system (force plate or motion capture).
* IMU angles depend on sensor mounting and calibration.
## 📧 Contact
For any inquiries, please contact me at: **mooeyad@gmail.com**
