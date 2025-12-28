import numpy as np

from config import HOOP_OFFSET, Z_HOME, Q_PARK, STICK_HEIGHT, HOVER_HEIGHT

def first_move(robot):
    robot.move_to_q(Q_PARK)
    robot.wait_for_motion_stop()


def move(robot, x, y, z = Z_HOME):
    current_q = robot.get_q()
    best_q = None
    min_diff = float('inf')
    best_phi = 0.0

    possible_angles = np.linspace(-np.pi, np.pi, 72) 
    found_solution = False

    for test_phi in possible_angles:

        x_m3 = x - HOOP_OFFSET * np.cos(test_phi)
        y_m3 = y - HOOP_OFFSET * np.sin(test_phi)

        solutions = robot.ik(x_m3, y_m3, z, test_phi)
        
        if not solutions:
            continue # Nedosáhne, zkusíme jiný úhel
            
        found_solution = True

        for sol in solutions:
 
            diff = np.sum(np.abs(sol - current_q))
            
            if diff < min_diff:
                min_diff = diff
                best_q = sol
                best_phi = test_phi

    x_m3 = x - HOOP_OFFSET * np.cos(best_phi)
    y_m3 = y - HOOP_OFFSET * np.sin(best_phi)

    print(f"--- Cíl Lupy: [{x:.3f}, {y:.3f}] ---")
    print(f"--- Cíl Motoru M3: [{x_m3:.3f}, {y_m3:.3f}], Natočení: {np.degrees(best_phi):.1f}° ---")

    best_q = get_nearest_solution(robot, x_m3, y_m3, z + STICK_HEIGHT + HOVER_HEIGHT, best_phi)

    robot.move_to_q(best_q)
    robot.wait_for_motion_stop()
    print("Pohyb dokončen.")
    return True

def get_nearest_solution(robot, x, y, z, phi):

    current_q = robot.get_q()
    all_solutions = robot.ik(x, y, z, phi)
    
    if not all_solutions:
        print("CHYBA: Bod je mimo dosah nebo neexistuje IK řešení.")
        return None

    best_solution = None
    min_diff = float('inf') 

    for sol in all_solutions:
        
        diff_vector = sol - current_q
        total_movement = np.sum(np.abs(diff_vector))

        if total_movement < min_diff:
            min_diff = total_movement
            best_solution = sol
    
    return best_solution
