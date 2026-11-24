import numpy as np

#writing the function to generate a sample of the code capacity model
#Given a physical error rate p, the function generates a random physical error on the data qubits

def sample_code_capacity_errors(p,n,rng):
    e_X=(rng.random(n)<p).astype(int)
    return e_X


#writing the depolarizing noise model where we are using 0,1,2,3 for pauli errors
    #with probability 1-p -> Identity (0)
    #with probability p/3 -> Pauli X (1)
    #with probability p/3 -> Pauli Z (2)
    #with probability p/3 -> Pauli Y (3). Y=iXZ, so a Y error counts in both X and Z

def sample_depolarizing_errors(p,n,rng):
    paulis=rng.choice(4,size=n,p=[1-p,p/3,p/3,p/3])
    error_X=np.isin(paulis,[1,3]).astype(int)
    error_Z=np.isin(paulis,[2,3]).astype(int)
    return error_X,error_Z
