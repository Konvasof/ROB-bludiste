import numpy as np
import os
import json

class SO3:
    """Reprezentace rotace"""
    def __init__(self, rotation_matrix=None):
        self.rot = (np.asarray(rotation_matrix) if rotation_matrix is not None else np.eye(3))

    @staticmethod
    def exp(rot_vector):
        v = np.asarray(rot_vector)
        theta = np.linalg.norm(v)
        if theta < 1e-6: return SO3() # Ochrana proti dělení nulou
        omega_arr = v/theta
        ss = np.array([[0, -omega_arr[2], omega_arr[1]],
                       [omega_arr[2], 0, -omega_arr[0]],
                       [-omega_arr[1], omega_arr[0], 0]])
        I = np.eye(3)
        rot = I + np.sin(theta)*ss + (1-np.cos(theta))*(ss@ss)
        return SO3(rotation_matrix=rot)

    def act(self, vector):
        return self.rot @ np.asarray(vector)
    
    def inverse(self):
        return SO3(rotation_matrix=self.rot.T)

    def __mul__(self, other):
        return SO3(rotation_matrix=self.rot@other.rot)

    def ry(self, angle):
        result = SO3()
        result.rot = np.array([[np.cos(angle), 0, np.sin(angle)],
                               [0,1,0],
                               [-np.sin(angle), 0, np.cos(angle)]])
        return result

    def rz(self, angle):
        result = SO3()
        result.rot = np.array([[np.cos(angle), -np.sin(angle), 0],
                               [np.sin(angle), np.cos(angle), 0],
                               [0, 0, 1]])
        return result

class SE3:
    """Reprezentace transformace"""
    def __init__(self, translation=None, rotation=None):
        self.translation = (np.asarray(translation) if translation is not None else np.zeros(3))
        self.rotation = rotation if rotation is not None else SO3()
    
    def __repr__(self):
        return f"{self.rotation} \t x:{self.translation[0]} y:{self.translation[1]} z:{self.translation[2]}"

    def __sub__(self, other):
        rot = (self.rotation - other.rotation)/2 + self.rotation
        trs = (self.translation - other.translation)/2 + self.translation

        return SE3(translation=trs, rotation=rot)

    def act(self, vector):
        # Aplikuje transformaci na bod: R*v + t
        return self.rotation.act(vector) + self.translation
        
    def inverse(self):
        # T^-1 = [R^T, -R^T * t]
        inv_rot = SO3(rotation_matrix=self.rotation.rot.T)
        inv_trans = -inv_rot.act(self.translation)
        return SE3(translation=inv_trans, rotation=inv_rot)

    def __mul__(self, other):
        # Skládání transformací
        new_rot = SO3(rotation_matrix=self.rotation.rot @ other.rotation.rot)
        new_trans = self.translation + self.rotation.act(other.translation)
        return SE3(translation=new_trans, rotation=new_rot)

def load_json_data(path):
    if not os.path.exists(path):
        return {} 
    with open(path, 'r') as f:
        return json.load(f)

def save_json_data(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
    