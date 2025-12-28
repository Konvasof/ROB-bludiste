import cv2
import numpy as np
import config

import utils 

def run_pnp_calibration(robot_points_3d, image_points_2d):
    print("--- START KALIBRACE (PnP) ---")

    try:
        data = utils.load_json_data(config.PATH_CALIB_DATA)
        K = np.array(data['K'], dtype=np.float32)
        D = np.array(data['D'], dtype=np.float32)
    except Exception as e:
        print(f"CHYBA: Nelze načíst K/D ({e})")
        return

    obj_pts = np.array(robot_points_3d, dtype=np.float32)
    img_pts = np.array(image_points_2d, dtype=np.float32)

    success, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D)

    if not success:
        print("Kalibrace selhala (solvePnP nenašlo řešení).")
        return

    # Převod na matici 4x4
    # PnP vrací Transformaci: Base -> Camera
    R, _ = cv2.Rodrigues(rvec)
    
    T2_matrix = np.eye(4)
    T2_matrix[:3, :3] = R
    T2_matrix[:3, 3] = tvec.flatten()

    data['T2'] = T2_matrix.tolist()
    utils.save_json_data(config.PATH_CALIB_DATA, data)
    print(f"Uložena do JSONu matice T2 (Base -> Camera):\n{T2_matrix}")

if __name__ == "__main__":
    # ZDE BY BYL KÓD PRO SBĚR DAT Z ROBOTA
    # Pro ukázku jen mock data:
    
    # Příklad: Robotí body [x, y, z]
    mock_robot_pts = [
        [0.4, 0.0, 0.2],
        [0.5, 0.1, 0.2],
        [0.4, -0.1, 0.3],
        [0.45, 0.0, 0.25]
    ]
    # Příklad: Kde tyto body vidí kamera [u, v]
    mock_img_pts = [
        [960, 540],
        [1000, 600],
        [900, 500],
        [950, 550]
    ]
    
    run_pnp_calibration(mock_robot_pts, mock_img_pts)
