import numpy as np
import config

from utils import SE3, SO3, load_json_data

def get_base_to_camera_transform():
 
    try:

        data = load_json_data(config.PATH_CALIB_DATA)
        
        if 'T2' not in data:
            raise ValueError("V JSONu chybí klíč 'T2'. Spusť calibration.py pro kalibraci.")

        t2_list = data['T2']
        T_matrix = np.array(t2_list, dtype=np.float32)

        rot_mat = T_matrix[:3, :3]
        trans_vec = T_matrix[:3, 3]

        se3_base_to_cam = SE3(translation=trans_vec, rotation=SO3(rotation_matrix=rot_mat))
        return se3_base_to_cam.inverse()

    except Exception as e:
        print(f"VAROVÁNÍ (t2.py): {e}")
        return None  