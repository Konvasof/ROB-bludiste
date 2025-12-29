import cv2
import numpy as np

# Cesta k souboru s kalibračními daty
PATH_CALIB_DATA = "calibration_data.json"  # Uložená data z T2/T3/kalibrace

# Ulozeni markers.png
SAVE_MARKERS_IMAGE = "markers.png"

# Slozka s obrázky pro kalibraci kamery
CALIBRATION_IMAGE_FOLDER = "photos_of_charuco"

# Kalibrační body pro jednorázovou kalibraci T2
KNOWN_MARKER_POS = [Tvoje_X, Tvoje_Y, Tvoje_Z]

# Parametry robota 
HOOP_OFFSET = 0.135 # Délka lupy
Z_HOME = 0.50  # V této výšce z je defaultně robot
Q_PARK = [0.8, -0.45, 0.0, 1.57] # Pozice na focení 
STICK_HEIGHT = 0.20    # Výška tyčky (20 cm)
HOVER_HEIGHT = 0.05    # Jak vysoko nad tyčkou zastavit (5 cm)

# Parametry ArUco 
ARUCO_SIZE = 0.04 # 4 cm
DICT = cv2.aruco.DICT_4X4_50 

# parametry pro ChaRuco
SQUARES_X = 6      # Počet čtverců horizontálně
SQUARES_Y = 9      # Počet čtverců vertikálně
SQUARE_LENGTH = 0.030 # Délka strany čtverce v metrech (např. 3.4 cm)
MARKER_LENGTH = 0.022 # Délka strany ArUco markeru v metrech (např. 2.5 cm)

# Parametry z kalibrace
CAMERA_MATRIX = np.array([[3731.25, 0.0, 652.95], 
                          [0.0, 3730.07, 505.23], 
                          [0.0, 0.0, 1.0]]) 
DIST_COEFFS = np.array([[-0.095, -9.529, -0.0036, 0.00079, 190.83]])

# Určuju, jestli chci spocitat nove K,D,T2,T3 nebo pouzit nahrana z JSONu
# True, pokud uz matice mam v jsonu, False, pokud chci spocitat nove
K = True  # Kamera matice
D = True  # Distortion koeficienty   
T1 = None   # Transformace base->ee   
T2 = True   # Transformace kamera->robot
T3 = None   # Transformace objekt->kamera

# AKCE co chci provest pro ulohu bludiste
PERFORM_CALIBRATION = False # Chci aby se provedla kalibrace
PERFORM_PHOTOGRAPHY = True # Chci aby robot udelal fotku
PERFORM_ARUCO_DETECTION = True # Chci aby se provedla detekce ArUco markeru
PERFORM_COUNTING = True # Chci aby se provedl prepocet pro pohyb robota
PERFORM_RIDING_OVER_OBSTACLE = False # Chci aby robot najel nad bludiste 
PERFORM_GOING_DOWN = False # Chci aby robot sjel dolu
 