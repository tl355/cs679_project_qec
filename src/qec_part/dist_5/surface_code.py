import numpy as np

#Distance 5 surface code:
    #has 25 physical data qubits
    #has 12X stabilizers and 12Z stabilizers
    #4 of the stabilizers has weight- 2 for both X and Z type 
    #8 stabilizers have weight-4 for both X and Z type

d=5 #distance of code
n= d**2 #number of data qubits
data_qubits= np.arange(n).reshape(d,d)


#Representing the stabilizers by the list of data qubits on which they act
X_stabilizers = [
    # Weight-2 stabilizers
    [0, 1],
    [2, 3],
    [21, 22],
    [23, 24],

    # Weight-4 stabilizers
    [1, 2, 6, 7],
    [3, 4, 8, 9],
    [5, 6, 10, 11],
    [7, 8, 12, 13],
    [11, 12, 16, 17],
    [13, 14, 18, 19],
    [15, 16, 20, 21],
    [17, 18, 22, 23]
]

Z_stabilizers = [
    # Weight-2 stabilizers
    [5, 10],
    [15, 20],
    [4, 9],
    [14, 19],

    # Weight-4 stabilizers
    [0, 1, 5, 6],
    [2, 3, 7, 8],
    [6, 7, 11, 12],
    [8, 9, 13, 14],
    [10, 11, 15, 16],
    [12, 13, 17, 18],
    [16, 17, 21, 22],
    [18, 19, 23, 24]
]

#Building the Parity check matrices
HX=np.zeros((len(X_stabilizers),n),dtype=int)
HZ=np.zeros((len(Z_stabilizers),n),dtype=int)
for i,qubits in enumerate(X_stabilizers):
    HX[i,qubits]=1
for i,qubits in enumerate(Z_stabilizers):
    HZ[i,qubits]=1

#Logical operators
Logical_Z = np.zeros(n, dtype=int)
Logical_Z[[0, 1, 2, 3, 4]] = 1

Logical_X = np.zeros(n, dtype=int)
Logical_X[[0, 5, 10, 15, 20]] = 1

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
