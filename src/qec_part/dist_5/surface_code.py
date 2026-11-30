import numpy as np
from collections import deque

#Distance 5 surface code: 25 data qubits, 12 X stabilizers and 12 Z stabilizers
#(4 weight-2 and 8 weight-4 stabilizers of each type)

d=5 #distance of code
n= d**2 #number of data qubits


#Stabilizers, given by the list of data qubits they act on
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

#Parity check matrices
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


#Pure errors: the i th pure error has syndrome 1 at position i and 0 elsewhere.
#Boundary-based construction: view the stabilizers as nodes of a graph plus one extra "boundary" node, and the data qubits as edges
#(a qubit touching two stabilizers joins them, a qubit touching one stabilizer joins it to the boundary).
#The i th pure error is the shortest path (fewest qubits) from stabilizer i to the boundary.
#Ties are broken deterministically (the search visits qubits in increasing index order).
def construct_boundary_pure_errors(H):
    m, n_qubits = H.shape
    boundary = m  #index of the boundary node
    adj = {v: [] for v in range(m + 1)}  #node -> list of (neighbour node, qubit)
    for q in range(n_qubits):
        stabs = np.flatnonzero(H[:, q])
        if len(stabs) == 2:
            a, b = stabs
            adj[a].append((b, q)); adj[b].append((a, q))
        elif len(stabs) == 1:
            a = stabs[0]
            adj[a].append((boundary, q)); adj[boundary].append((a, q))
        else:
            raise ValueError(f"qubit {q} touches {len(stabs)} stabilizers; expected 1 or 2")
    for v in adj:
        adj[v].sort(key=lambda t: t[1])
    #breadth-first search outward from the boundary node: parent[v] = (previous node, qubit used) on a shortest path from v to the boundary
    parent = {boundary: None}
    queue = deque([boundary])
    while queue:
        v = queue.popleft()
        for w, q in adj[v]:
            if w not in parent:
                parent[w] = (v, q)
                queue.append(w)
    pure_errors = np.zeros((m, n_qubits), dtype=int)
    for i in range(m):
        v = i
        while v != boundary:
            v, q = parent[v]
            pure_errors[i, q] ^= 1
    return pure_errors

boundary_pure_X_errors = construct_boundary_pure_errors(HZ)  #pure errors for X errors (detected by the Z-type checks)
boundary_pure_Z_errors = construct_boundary_pure_errors(HX)  #pure errors for Z errors (detected by the X-type checks)


#simple decoder: the correction is the sum of the pure errors of the flipped syndrome bits
def simple_decoder(syndrome, pure_errors):
    Corr=np.zeros(n,dtype=int)
    for i,s_i in enumerate(syndrome):
        if s_i==1:
            Corr=(Corr+pure_errors[i])%2
    return Corr


#checks:
assert np.all((HX@HZ.T)%2==0) #the stabilizers commute
assert (Logical_X@Logical_Z)%2==1 #logical X and logical Z anticommute
assert np.all((HX@Logical_Z)%2==0) #logical Z commutes with the X stabilizers
assert np.all((HZ@Logical_X)%2==0) #logical X commutes with the Z stabilizers
assert np.array_equal((boundary_pure_X_errors@HZ.T)%2,np.eye(len(HZ),dtype=int)) #the i th pure X error has syndrome e_i
assert np.array_equal((boundary_pure_Z_errors@HX.T)%2,np.eye(len(HX),dtype=int)) #the i th pure Z error has syndrome e_i
print("All checks passed!")
