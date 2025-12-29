import numpy as np

# Cesta k tvému souboru
file_path = "dist.npy" 

try:
    data = np.load(file_path)
    print(f"--- OBSAH SOUBORU {file_path} ---")
    print(f"Shape (rozměry): {data.shape}")
    print(f"Dtype (typ dat): {data.dtype}")
    print("Data:")
    print(data)
except Exception as e:
    print(f"Chyba při načítání: {e}")
"""
--- OBSAH SOUBORU k.npy ---
Shape (rozměry): (3, 3)
Dtype (typ dat): float64
Data:
[[7.44773592e+03 0.00000000e+00 1.31559962e+03]
 [0.00000000e+00 7.43562205e+03 9.77797522e+02]
 [0.00000000e+00 0.00000000e+00 1.00000000e+00]]



 --- OBSAH SOUBORU dist.npy ---
Shape (rozměry): (5, 1)
Dtype (typ dat): float64
Data:
[[-1.68113000e-01]
 [-4.85262401e+00]
 [ 8.12187293e-03]
 [-2.48049362e-04]
 [ 6.78948313e+01]]
"""
