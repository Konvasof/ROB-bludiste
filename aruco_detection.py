import numpy as np
import cv2
import sys
import copy

import utils 
import t3
import initialize


def analyze_markers_and_get_midpoint(image, save_filename="markers.png"):

    target_T3, markers_dict, det_data = t3.get_t3_camera_to_object(image, save=False)

    corners, ids, rvecs, tvecs, mtx, dist = det_data
    vis_img = image.copy()

    # Získání středu obrazu 
    height, width = vis_img.shape[:2]
    center_x, center_y = width // 2, height // 2

    # Vykreslení kříže kamery 
    cv2.line(vis_img, (center_x - 20, center_y), (center_x + 20, center_y), (255, 0, 0), 2)
    cv2.line(vis_img, (center_x, center_y - 20), (center_x, center_y + 20), (255, 0, 0), 2)
    cv2.putText(vis_img, "KAMERA (0,0)", (center_x + 10, center_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    if not markers_dict:
        print("Žádné markery.")
        return None, vis_img

    #  Vykreslení všech markerů
    cv2.aruco.drawDetectedMarkers(vis_img, corners, ids)
    for i in range(len(ids)):
        cv2.drawFrameAxes(vis_img, mtx, dist, rvecs[i][0], tvecs[i][0], 0.03)

    # Logika středu 
    if len(markers_dict) >= 2:
        sorted_ids = sorted(markers_dict.keys())
        id1, id2 = sorted_ids[0], sorted_ids[1]
        
        T3_1 = markers_dict[id1]
        T3_2 = markers_dict[id2]
        
        # Výpočet středu v 3D 
        mid_trans = (T3_1.translation + T3_2.translation) / 2.0
        
        # Vytvoření cílové transformace
        target_T3 = utils.SE3(translation=mid_trans, rotation=T3_1.rotation)

        # Získání pixelových souřadnic markerů pro kreslení
        idx1 = list(ids.flatten()).index(id1)
        idx2 = list(ids.flatten()).index(id2)
        
        c1 = np.mean(corners[idx1][0], axis=0).astype(int)
        c2 = np.mean(corners[idx2][0], axis=0).astype(int)
        
        # Pixelová souřadnice středu Targetu
        mid_px = ((c1 + c2) / 2).astype(int)

        # Spojnice mezi markery
        cv2.line(vis_img, tuple(c1), tuple(c2), (0, 255, 255), 1)
        
        # Bod Targetu
        cv2.circle(vis_img, tuple(mid_px), 8, (0, 0, 255), -1)
        cv2.putText(vis_img, "TARGET", (mid_px[0]+10, mid_px[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        # Čára od kamery ke středu
        cv2.line(vis_img, (center_x, center_y), tuple(mid_px), (0, 255, 255), 2)
        
        # Výpočet vzdálenosti od kamery
        dist_from_cam = np.linalg.norm(mid_trans[:2])
        
        # Výpis vzdálenosti nad čáru
        text_x = (center_x + mid_px[0]) // 2
        text_y = (center_y + mid_px[1]) // 2 - 20
        cv2.putText(vis_img, f"{dist_from_cam*100:.1f} cm", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)           
    else:
        print("Málo markerů pro výpočet středu.")
        cv2.putText(vis_img, "NEED 2 MARKERS", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # Uložení obrázku
    cv2.imwrite(save_filename, vis_img)
    
    # Vracím Target a Obrázek
    return target_T3, vis_img

if __name__ == "__main__":
    camera = initialize.camera
    img = camera.grab_image()

    if img is None:
        print("Chyba: Žádný obraz.")
    else:
        target_T3, debug_img = analyze_markers_and_get_midpoint(img, save_filename="markers.png")

        if not target_T3:
                print("Nepodařilo se detekovat střed.")
                camera.close()
                sys.exit()
        else:
            height, width = debug_img.shape[:2]
            new_width = int(width * 0.5)
            new_height = int(height * 0.5)
            resized_img = cv2.resize(debug_img, (new_width, new_height), interpolation=cv2.INTER_AREA)
            cv2.imshow("Detekce Aruco", resized_img)
            cv2.waitKey(10000)  # Zobrazit na 10 sekund
            cv2.destroyAllWindows()

       
    camera.close()
