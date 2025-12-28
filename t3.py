import cv2
import numpy as np
import json
import os

from utils import SE3, SO3
import config 

def load_camera_params():

    try:
        with open(config.PATH_CALIB_DATA, 'r') as f:
            data = json.load(f)
        K = np.array(data['K'], dtype=np.float32)
        D = np.array(data['D'], dtype=np.float32)
        return K, D
    except Exception as e:
        print(f"Varování: Nepodařilo se načíst parametry z JSON ({e}), používám default.")

def se3_to_matrix(se3_obj):
    
    transform = np.eye(4)
    transform[:3, :3] = se3_obj.rotation.rot  # 3x3 rotace
    transform[:3, 3] = se3_obj.translation    # 1x3 translace
    return transform

def save_t3_to_json(t3_se3):

    # Převod SE3 -> NumPy 4x4 -> Python List (pro JSON)
    t3_matrix = se3_to_matrix(t3_se3)
    t3_list = t3_matrix.tolist()

    # Načtení existujících dat
    if os.path.exists(config.PATH_CALIB_DATA):
        with open(config.PATH_CALIB_DATA, 'r') as f:
            data = json.load(f)
    else:
        data = {}

    # Update klíče T3
    data['T3'] = t3_list
    print(f"Ukládám T3 do {config.PATH_CALIB_DATA}...")

    # Zápis zpět do souboru
    with open(config.PATH_CALIB_DATA, 'w') as f:
        json.dump(data, f, indent=4) 

def get_t3_camera_to_object(image, save=False):

    camera_matrix, dist_coeffs = load_camera_params()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.DICT)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    
    corners, ids, _ = detector.detectMarkers(gray)
    
    markers_dict = {}
    rvecs, tvecs = None, None
    target_T3 = None # tyčka
    
    if ids is not None and len(ids) > 0:
        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, config.MARKER_SIZE, camera_matrix, dist_coeffs)
        
        for i in range(len(ids)):
            id_num = ids[i][0]
            rotation = SO3.exp(rvecs[i][0])
            translation = tvecs[i][0]
            markers_dict[id_num] = SE3(translation=translation, rotation=rotation)

        if len(markers_dict) >= 2:
            sorted_ids = sorted(markers_dict.keys())
            
            m1 = markers_dict[sorted_ids[0]]
            m2 = markers_dict[sorted_ids[1]]
            
            mid_translation = (m1.translation + m2.translation) / 2.0
            
            target_T3 = SE3(translation=mid_translation, rotation=m1.rotation)
            
            if save:
                save_t3_to_json(target_T3)

    detection_data = (corners, ids, rvecs, tvecs, camera_matrix, dist_coeffs)
    
    return target_T3, markers_dict, detection_data

if __name__ == "__main__":
    corners, ids, rvecs, tvecs, camera_matrix, dist_coeffs = get_t3_camera_to_object("markers.png", save=True)
