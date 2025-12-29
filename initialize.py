import cv2
import time

from ctu_bosch_sr450 import RobotBosch
from ctu_bosch_sr450.basler_camera import BaslerCamera

def init_robot_and_camera():
    # Inicilizace robota
    print("Startuji robota...")
    robot = RobotBosch(tty_dev="/dev/ttyUSB_Robot")
    robot.initialize()

    # Inicilizace kamery
    print("Startuji kameru...")
    camera = BaslerCamera()
    try:
        camera.connect_by_name("camera-bosch")
        camera.open()
        time.sleep(1.0)
    except Exception as e:
        print(f"Chyba kamery: {e}")
        exit() # Nebo raise Exception
        
    return robot, camera
