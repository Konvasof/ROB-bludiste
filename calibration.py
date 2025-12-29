import cv2
import numpy as np
import config
import glob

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

def calibrate_intrinsics_charuco(image_folder):
    print(f"--- START KALIBRACE KAMERY (Intrinsics) pro získání K,D ze složky: {config.CALIBRATION_IMAGE_FOLDER} ---")

    # Definice slovníku a boardu
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.DICT)
    board = cv2.aruco.CharucoBoard((config.SQUARES_X, config.SQUARES_Y), config.SQUARE_LENGTH, config.MARKER_LENGTH, aruco_dict)
    
    all_charuco_corners = []
    all_charuco_ids = []
    
    # Načtení obrázků
    images = glob.glob(f"{config.CALIBRATION_IMAGE_FOLDER}/*.png")
    print(f"Nalezeno {len(images)} snímků.")
    
    if len(images) == 0:
        print("CHYBA: Žádné obrázky nenalezeny.")
        return

    image_size = None

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if image_size is None:
            image_size = gray.shape[::-1]

        # Detekce markerů
        detector = cv2.aruco.ArucoDetector(aruco_dict)
        corners, ids, _ = detector.detectMarkers(gray)

        if len(ids) > 0:
            # Interpolace ChArUco rohů
            ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                corners, ids, gray, board
            )
            
            if charuco_corners is not None and len(charuco_corners) > 20:
                all_charuco_corners.append(charuco_corners)
                all_charuco_ids.append(charuco_ids)
            else:
                print(f"SKIP: {fname} (málo rohů)")
        else:
            print(f"SKIP: {fname} (žádné markery)")

    if len(all_charuco_corners) < 10:
        print("CHYBA: Nedostatek dobrých snímků pro kalibraci.")
        return
    
    # Samotná kalibrace
    ret, K, D, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(all_charuco_corners, all_charuco_ids, board, image_size, None, None)

    if ret:
        print("--- KALIBRACE ÚSPĚŠNÁ ---")
        print(f"K (Camera Matrix):\n{K}")
        print(f"D (Distortion):\n{D}")
        
        # Uložení do JSONu
        try:
            data = utils.load_json_data(config.PATH_CALIB_DATA)
            
            data['K'] = K.tolist()
            data['D'] = D.tolist()
            
            utils.save_json_data(config.PATH_CALIB_DATA, data)
            print("Uloženo do calibration_data.json")           
        except Exception as e:
            print(f"Chyba při ukládání: {e}")
    else:
        print("Kalibrace selhala.")

def collect_pnp_data(robot, camera):
    print("--- START AUTOMATICKÉHO SBĚRU DAT (PnP) ---")

    test_positions = [
        # [x, y, z, phi]
        [0.40,  0.00, 0.20, 0.0],  # Střed
        [0.45,  0.10, 0.20, 0.2],  # Vpravo
        [0.45, -0.10, 0.20, -0.2], # Vlevo
        [0.35,  0.05, 0.25, 0.1],  # Blíž a výš
        [0.50,  0.00, 0.15, 0.0],  # Dál a níž
        [0.42,  0.08, 0.18, 0.3],
        [0.42, -0.08, 0.18, -0.3],
    ]

    robot_points_3d = [] # Body v prostoru robota (Base)
    image_points_2d = [] # Body v obraze (Pixely)

    for i, pose in enumerate(test_positions):
        tx, ty, tz, tphi = pose
        print(f"[{i+1}/{len(test_positions)}] Jedu na: X={tx}, Y={ty}, Z={tz}")

        # A) Pohyb robota (použijeme IK)
        # Poznámka: Posíláme robota tak, aby marker (ne příruba) byl na souřadnicích tx, ty
        # Musíme ale vědět, jak nastavit klouby.
        # Zjednodušení: Pošleme tam robota "nějak" a pak přečteme přesnou polohu FK.
        
        # Výpočet pozice motoru, aby se tam dostal (inverze tvé logiky v moves)
        # x_motor = tx - offset * cos(phi) ... to je složité řešit zde.
        # Jednodušší: Pošleme motor na souřadnice a pak dopočítáme, kde skončil marker.
        
        sol = robot.ik(tx, ty, tz, tphi)
        if not sol:
            print(" -> Nedosáhnu, přeskakuji.")
            continue
            
        # Vybereme nejbližší řešení
        current_q = robot.get_q()
        best_q = min(sol, key=lambda q: np.sum(np.abs(q - current_q)))
        
        robot.move_to_q(best_q)
        robot.wait_for_motion_stop()
        time.sleep(1.0) # Uklidnění

        # B) Kde přesně je teď marker? (Realita)
        # Získáme aktuální Q a spočítáme Forward Kinematics (FK)
        real_q = robot.get_q()
        # fk() vrací matici 4x4 nebo [x,y,z,phi,...] - Záleží na knihovně Bosch!
        # Předpokládám, že fk vrací matici koncového bodu (Flange).
        flange_pose = robot.fk(real_q) 
        
        # Pokud fk vrací matici 4x4:
        flange_x, flange_y, flange_z = flange_pose[:3, 3]
        
        # !!! KLÍČOVÝ BOD 2.c z tvého zadání !!!
        # Dopočítat pozici MARKERU (ne příruby).
        # Musíš znát aktuální natočení posledního kloubu (nebo celé ruky).
        # Zjednodušeně, pokud je marker v ose ramene:
        
        # Úhel natočení (z Q nebo FK)
        # U SCARA robotů je to součet úhlů prvních kloubů nebo hodnota rotace v Z.
        # Zde musíme použít ten 'tphi', na který jsme jeli, nebo ho vytáhnout z FK.
        real_phi = tphi # Pro zjednodušení (pokud robot dojel přesně)

        # Aplikace offsetu (Vzoreček z obrázku)
        # x_marker = x_flange + 0.135 * cos(phi)
        # Zkontroluj znaménko (+/-) podle toho, kam trčí nástroj!
        marker_x = flange_x + config.HOOP_OFFSET * np.cos(real_phi)
        marker_y = flange_y + config.HOOP_OFFSET * np.sin(real_phi)
        marker_z = flange_z # Předpokládáme, že marker je ve stejné výšce jako flange (nebo přičti výšku)

        # C) Focení a detekce
        img = camera.grab_image()
        if img is None: continue

        # Použijeme t3 pro detekci markeru
        # Potřebujeme jen PIXELY středu markeru.
        # Upravíme volání t3, aby nám vrátilo raw data
        _, markers_dict, det_data = t3.get_t3_camera_to_object(img, save=False)
        
        # det_data = (corners, ids, ...)
        corners = det_data[0]
        ids = det_data[1]

        if ids is not None and len(ids) > 0:
            # Vezmeme první nalezený marker
            # corners je list polí. corners[0] je první marker, shape (1, 4, 2)
            c = corners[0][0] # 4 rohy markeru
            center_x = np.mean(c[:, 0])
            center_y = np.mean(c[:, 1])
            
            image_points_2d.append([center_x, center_y])
            robot_points_3d.append([marker_x, marker_y, marker_z])
            print(f" -> OK. Marker na: [{marker_x:.3f}, {marker_y:.3f}] -> Pixel: [{center_x:.0f}, {center_y:.0f}]")
        else:
            print(" -> Marker na fotce nenalezen!")

    return robot_points_3d, image_points_2d

if __name__ == "__main__":   
    run_pnp_calibration(mock_robot_pts, mock_img_pts)
