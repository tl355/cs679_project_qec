import numpy as np

# Distance 7 rotated surface code:
# 49 physical data qubits
# 24 X stabilizers and 24 Z stabilizers
# For each type: 6 weight-2 and 18 weight-4 stabilizers

d = 7
n = d**2
data_qubits = np.arange(n).reshape(d, d)


#Representing the stabilizers by the list of data qubits on which they act
# Representing stabilizers by the list of data qubits on which they act

X_stabilizers = [
    # Weight-2 stabilizers
    [0, 1],
    [2, 3],
    [4, 5],
    [43, 44],
    [45, 46],
    [47, 48],

    # Weight-4 stabilizers
    [1, 2, 8, 9],
    [3, 4, 10, 11],
    [5, 6, 12, 13],
    [7, 8, 14, 15],
    [9, 10, 16, 17],
    [11, 12, 18, 19],
    [15, 16, 22, 23],
    [17, 18, 24, 25],
    [19, 20, 26, 27],
    [21, 22, 28, 29],
    [23, 24, 30, 31],
    [25, 26, 32, 33],
    [29, 30, 36, 37],
    [31, 32, 38, 39],
    [33, 34, 40, 41],
    [35, 36, 42, 43],
    [37, 38, 44, 45],
    [39, 40, 46, 47]
]

Z_stabilizers = [
    # Weight-2 stabilizers
    [7, 14],
    [21, 28],
    [35, 42],
    [6, 13],
    [20, 27],
    [34, 41],

    # Weight-4 stabilizers
    [0, 1, 7, 8],
    [2, 3, 9, 10],
    [4, 5, 11, 12],
    [8, 9, 15, 16],
    [10, 11, 17, 18],
    [12, 13, 19, 20],
    [14, 15, 21, 22],
    [16, 17, 23, 24],
    [18, 19, 25, 26],
    [22, 23, 29, 30],
    [24, 25, 31, 32],
    [26, 27, 33, 34],
    [28, 29, 35, 36],
    [30, 31, 37, 38],
    [32, 33, 39, 40],
    [36, 37, 43, 44],
    [38, 39, 45, 46],
    [40, 41, 47, 48]
]


#Building the Parity check matrices
HX=np.zeros((len(X_stabilizers),n),dtype=int)
HZ=np.zeros((len(Z_stabilizers),n),dtype=int)
for i,qubits in enumerate(X_stabilizers):
    HX[i,qubits]=1
for i,qubits in enumerate(Z_stabilizers):
    HZ[i,qubits]=1

# Logical operators
# Logical Z: horizontal string along the top row
# Logical X: vertical string along the left column

Logical_Z = np.zeros(n, dtype=int)
Logical_Z[[0, 1, 2, 3, 4, 5, 6]] = 1

Logical_X = np.zeros(n, dtype=int)
Logical_X[[0, 7, 14, 21, 28, 35, 42]] = 1
#Pure errors
#The i th pure error should affect the ith stabilizer and leave a syndrome which is 1 at the ith position

def construct_pure_errors(H):
    m, n = H.shape
    A = H.copy().astype(int)
    R = np.eye(m, dtype=int)
    pivot_cols = []
    pivot_row = 0

    for col in range(n):
        candidates = np.where(A[pivot_row:, col] == 1)[0]
        if len(candidates) == 0:
            continue
        r = pivot_row + candidates[0]
        # Swap rows to bring the pivot into position
        A[[pivot_row, r]] = A[[r, pivot_row]]
        R[[pivot_row, r]] = R[[r, pivot_row]]
        # Eliminate all other 1s in the pivot column
        for i in range(m):
            if i != pivot_row and A[i, col] == 1:
                A[i] = (A[i] + A[pivot_row]) % 2
                R[i] = (R[i] + R[pivot_row]) % 2
        pivot_cols.append(col)
        pivot_row += 1
        if pivot_row == m:
            break
    if pivot_row != m:
        raise ValueError("H does not have full row rank")
    pure_errors = np.zeros((m, n), dtype=int)
    pure_errors[:, pivot_cols] = R.T
    return pure_errors

pure_X_errors = construct_pure_errors(HZ)
pure_Z_errors = construct_pure_errors(HX)


#simple decoder function
def simple_decoder(syndrome, pure_errors):
    Corr=np.zeros(n,dtype=int)#correction 
    for i,s_i in enumerate(syndrome):
        if s_i==1:
            Corr=(Corr+pure_errors[i])%2
    return Corr


#checks:
assert np.all((HX@HZ.T)%2==0) #check that the stabilizers commute
assert (Logical_X@Logical_Z)%2==1 #check that logical X and logical Z anticommute
assert np.all((HX@Logical_Z)%2==0) #check that logical Z commutes with X stabilizers
assert np.all((HZ@Logical_X)%2==0) #check that logical X commutes with Z stabilizers
print("All checks passed!")
