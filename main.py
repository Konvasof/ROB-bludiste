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
import moves 
import initialize
import aruco_detection

warnings.filterwarnings("ignore", category=RuntimeWarning)

if __name__ == "__main__":
    print("Spuštěn hlavní program main.py ROB_sofi")
    print("\n" + "="*30)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Inicializuji robota a kameru...")
    robot, camera = initialize.init_robot_and_camera()  
    test_img = camera.grab_image()
    if test_img is not None:
        h, w = test_img.shape[:2]
        print(f"AKTUÁLNÍ ROZLIŠENÍ OBRAZU: {w} x {h}")
        print(f"   (Očekávaný střed dle kalibrace: {w/2:.0f}, {h/2:.0f})")
        print(f"   (Vypočítaný střed v K: {config.K[0][2]:.0f}, {config.K[1][2]:.0f})")
    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    print("Načítám kalibrační data..., K, D, T2, T3")
    if config.K is None or config.D is None or config.T2 is None or config.T3 is None:
        try:
            calib_data = utils.load_json_data(config.PATH_CALIB_DATA)
            if config.K is None: 
                config.K = calib_data['K']
                config.K = np.array(config.K, dtype=np.float32) * 2.0
                config.K[2, 2] = 1.0  # Poslední prvek musí zůstat 1!
            if config.D is None: config.D = calib_data['D']
            if config.T2 is None: config.T2 = calib_data['T2']
            if config.T3 is None: config.T3 = calib_data['T3']
        except Exception as e:
            print(f"Soubor s daty nelze načíst nebo je poškozen ({e})")
    print("\n" + "-"*10)
    time.sleep(1.0)
    #______________________________________________________________________________
    if config.PERFORM_PHOTOGRAPHY:
        print("Přesouvám robota do pozice pro focení...")
        moves.first_move(robot)
        print("\n" + "-"*10)
        time.sleep(1.0)
    #______________________________________________________________________________
    if config.PERFORM_CALIBRATION:
        print("Začínám kalibraci...")
        calibration.calibrate_intrinsics_charuco(config.CALIBRATION_IMAGE_FOLDER)
        #calibration.run_pnp_calibration(robot_points_3d, image_points_2d)
        print("\n" + "-"*10)
        time.sleep(1.0)
    #______________________________________________________________________________
    if config.PERFORM_ARUCO_DETECTION:
        print("Spouštím detekci Aruco markerů...")
        target_T3, _ = aruco_detection.analyze_markers_and_get_midpoint(image=camera.grab_image(), save_filename=config.SAVE_MARKERS_IMAGE)
        print("Mapa markerů uložena jako 'markers.png'")
        print("\n" + "-"*10)
        time.sleep(1.0)
    #______________________________________________________________________________
    if config.T1 is None:
        print("Výpočet T1_base->ee...")
        print("\n" + "-"*10)
        time.sleep(1.0)
    #______________________________________________________________________________
    if config.T2 is None:
        print("Výpočet T2_camera->base...")
        #calibration.calculate_t2_single_point(camera.grab_image(), config.KNOWN_MARKER_POS)
        T_camera_to_robot = t2.get_camera_to_base_transform()
        print("\n" + "-"*10)
        time.sleep(1.0)
    #______________________________________________________________________________
    if config.T3 is None:
        print("Výpočet T3_objekt->camera...")
        T3_matrix = np.array(config.T3)
        rot_mat = T3_matrix[:3, :3]
        trans_vec = T3_matrix[:3, 3]

        target_T3 = utils.SE3(translation=trans_vec, rotation=utils.SO3(rotation_matrix=rot_mat))
        print("\n" + "-"*10)
        time.sleep(1.0)
    #______________________________________________________________________________
    if config.PERFORM_COUNTING:
        print("Výpočet pozice robota nad středem markerů...")
        # Výpočet: (Kamera -> Robot) * (Objekt -> Kamera) || Cesta: Objekt ---> Kamera ---> Robot
        T2_se3_transform = None
        if config.T2 is None:
            T_base_object = T_camera_to_robot * target_T3  
        else:
            T2_matrix = np.array(config.T2, dtype=np.float32)
            rot_mat = T2_matrix[:3, :3]
            trans_vec = T2_matrix[:3, 3]

            T2_se3_transform = utils.SE3(translation=trans_vec, rotation=utils.SO3(rotation_matrix=rot_mat))

            T_base_object = T2_se3_transform * target_T3

        x_res, y_res, z_res = T_base_object.translation
        print(f"VÝSLEDEK: X={x_res:.4f}, Y={y_res:.4f}, Z={z_res:.4f}")
        print("\n" + "-"*10)
        time.sleep(1.0)
    #______________________________________________________________________________   
    if config.PERFORM_RIDING_OVER_OBSTACLE:
        ans = input(f"Mám jet na tuto pozici X={x_res:.4f}, Y={y_res:.4f}, Z={z_res:.4f}? (y=Ano / n=Ne): ")
        if ans.lower() == 'y':
            moves.move(robot, x_res, y_res, z=config.Z_HOME)  
            print("Jsem na místě. Čekám 15s...")
            time.sleep(15.0)
    #______________________________________________________________________________   
    # TODO: DODELAT SJÍŽDĚNÍ DO BLUDIŠTĚ
    if config.PERFORM_GOING_DOWN:
        print("Sjíždím do bludiště... (NEDODĚLÁNO)")
    #______________________________________________________________________________ 
    robot.soft_home()
    robot.wait_for_motion_stop()
    camera.close()
    print("\n" + "="*30)
    print("Konec programu main.py ROB_sofi")
