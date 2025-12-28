import numpy as np 
import time
import warnings
import cv2

from ctu_bosch_sr450 import RobotBosch
from ctu_bosch_sr450.basler_camera import BaslerCamera

import config
import utils
import calibration
import t2
import t3
import ROB_bludiste.moves as moves
import initialize
import aruco_detection

warnings.filterwarnings("ignore", category=RuntimeWarning)

if __name__ == "__main__":
    print("Spuštěn hlavní program main.py ROB_bludiste")
    print("\n" + "="*30)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Inicializuji robota a kameru...")
    robot, camera = initialize.robot, initialize.camera  
    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Načítám kalibrační data..., K, D, T2, T3")
    calib_data = utils.load_data(config.PATH_CALIB_DATA)
    K = calib_data['K']
    D = calib_data['D']
    T2 = calib_data['T2']
    T3 = calib_data['T3']
    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Přesouvám robota do pozice pro focení...")
    moves.first_move(robot)
    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Spouštím detekci Aruco markerů...")
    target_T3, _ = aruco_detection.analyze_markers_and_get_midpoint(image=camera.grab_image(), save_filename="markers.png")
    print("Mapa markerů uložena jako 'markers.png'")
    print("\n" + "-"*10)
    time.sleep(1.0)
    """
    #______________________________________________________________________________
    print("Výpočet T1_base->ee...")



    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Výpočet T2_camera->base...")
    T_camera_to_robot = t2.get_base_to_camera_transform()
    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Výpočet T3_objekt->camera...")



    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Výpočet pozice robota nad středem markerů...")
    # Výpočet: (Kamera -> Robot) * (Objekt -> Kamera) || Cesta: Objekt ---> Kamera ---> Robot
    T_base_object = T_camera_to_robot * target_T3
    
    x_res, y_res, z_res = T_base_object.translation


    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    """
    ans = input(f"Mám jet na tuto pozici X={x_res:.4f}, Y={y_res:.4f}, Z={z_res:.4f}? (y=Ano / n=Ne): ")
    if ans.lower() == 'y':
        moves.move(robot, x_res, y_res, z=config.Z_HOME)  
        print("Jsem na místě. Čekám 15s...")
        time.sleep(15.0)
        robot.soft_home()
        print("Konec programu.")
