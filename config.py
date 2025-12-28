import cv2
import numpy as np

# Cesta k souboru s kalibračními daty
PATH_CALIB_DATA = "calibration_data.json"  # Uložená data z T2/T3/kalibrace

# Parametry robota 
HOOP_OFFSET = 0.135 # Délka lupy
Z_HOME = 0.50  # V této výšce z je defaultně robot
Q_PARK = [0.8, -0.45, 0.0, 1.57] # Pozice na focení 
STICK_HEIGHT = 0.20    # Výška tyčky (20 cm)
HOVER_HEIGHT = 0.05    # Jak vysoko nad tyčkou zastavit (5 cm)

# Parametry ArUco 
ARUCO_SIZE = 0.04 # 4 cm
DICT = cv2.aruco.DICT_4X4_50 

# Parametry z kalibrace
CAMERA_MATRIX = np.array([[3731.25, 0.0, 652.95], 
                          [0.0, 3730.07, 505.23], 
                          [0.0, 0.0, 1.0]]) 
DIST_COEFFS = np.array([[-0.095, -9.529, -0.0036, 0.00079, 190.83]])
