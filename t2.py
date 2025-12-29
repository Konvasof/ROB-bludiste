import numpy as np
import cv2

import config
import utils

def get_camera_to_base_transform():
 
    try:
        data = utils.load_json_data(config.PATH_CALIB_DATA)
        
        if 'T2' not in data:
            raise ValueError("V JSONu chybí klíč 'T2'. Spusť calibration.py pro kalibraci.")

        t2_list = data['T2']
        T_matrix = np.array(t2_list, dtype=np.float32)

        rot_mat = T_matrix[:3, :3]
        trans_vec = T_matrix[:3, 3]

        se3_base_to_cam = utils.SE3(translation=trans_vec, rotation=utils.SO3(rotation_matrix=rot_mat))
        return se3_base_to_cam.inverse()

    except Exception as e:
        print(f"VAROVÁNÍ (t2.py): {e}")
        return None  
    
def calculate_t2_single_point(image, robot_xyz_coords):
    """
    Vypočítá T2 (Base -> Camera) pomocí jediného bodu/markeru.
    PŘEDPOKLAD: Marker je na stole orientován shodně s osami robota (X=X, Y=Y).
    
    Args:
        image: Snímek z kamery.
        robot_xyz_coords: List [x, y, z] - Kde přesně leží střed markeru v bázi robota.
    """
    print(f"--- START JEDNOBODOVÉ KALIBRACE EXTRINSICS ---")
    print(f"Zadaná pozice markeru v robotovi: {robot_xyz_coords}")

    # 1. Načtení Intrinsics (K, D)
    try:
        data = utils.load_json_data(config.PATH_CALIB_DATA)
        K = np.array(data['K'], dtype=np.float32)
        D = np.array(data['D'], dtype=np.float32)
    except Exception:
        print("CHYBA: V JSONu chybí K a D. Nejdřív spusť 'calibrate_intrinsics_charuco'!")
        return

    # 2. Detekce markeru (Získání T3: Camera -> Object)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.DICT)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None:
        print("CHYBA: Na fotce není vidět žádný marker!")
        return

    # Vezmeme první nalezený marker
    # estimatePoseSingleMarkers vrací rvec, tvec pro každý marker
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, config.ARUCO_SIZE, K, D)
    
    # T3 (Camera -> Object)
    r_cam_obj = utils.SO3.exp(rvecs[0][0])
    t_cam_obj = tvecs[0][0]
    T3_cam_to_obj = utils.SE3(translation=t_cam_obj, rotation=r_cam_obj)

    print(f"Detekováno T3 (Cam->Obj) ve vzdálenosti: {np.linalg.norm(t_cam_obj):.3f} m")

    # 3. Definice T_base_obj (Kde je marker v bázi)
    # Předpokládáme, že marker je srovnaný s osami robota -> Rotace je Identita (np.eye(3))
    r_base_obj = utils.SO3(rotation_matrix=np.eye(3)) 
    t_base_obj = np.array(robot_xyz_coords)
    T_base_to_obj = utils.SE3(translation=t_base_obj, rotation=r_base_obj)

    # 4. Výpočet T2 (Base -> Camera)
    # Rovnice: T_base_cam = T_base_obj * inv(T_cam_obj)
    # Vysvětlení: Cesta z Báze do Kamery vede přes Objekt.
    
    T2_base_to_cam = T_base_to_obj * T3_cam_to_obj.inverse()

    print("Vypočítané T2 (Base -> Camera):")
    print(T2_base_to_cam)
    
    # 5. Převod na matici a uložení do JSON
    # Převedeme SE3 objekt na 4x4 matici pro uložení
    T2_matrix = np.eye(4)
    T2_matrix[:3, :3] = T2_base_to_cam.rotation.rot
    T2_matrix[:3, 3] = T2_base_to_cam.translation

    # Update JSONu
    data['T2'] = T2_matrix.tolist()
    utils.save_json_data(config.PATH_CALIB_DATA, data)
    print("T2 úspěšně uloženo do calibration_data.json.")
