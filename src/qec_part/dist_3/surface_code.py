import numpy as np

#Distance 3 surface code:
    #has 9 physical data qubits
    #has 4 X stabilizers and 4Z stabilizers
    #2 of the stabilizers has weight- 2 and weight-4 for each of X and Z type

d=3 #distance of code
n= d**2 #number of data qubits
data_qubits= np.arange(n).reshape(d,d)


#Representing the stabilizers by the list of data qubits on which they act
X_stabilizers=[
[0,1],
[1,2,4,5],
[3,4,6,7],
[7,8]
]

Z_stabilizers=[
[3,6],
[0,1,3,4],
[4,5,7,8],
[2,5],
]

#Building the Parity check matrices
HX=np.zeros((len(X_stabilizers),n),dtype=int)
HZ=np.zeros((len(Z_stabilizers),n),dtype=int)
for i,qubits in enumerate(X_stabilizers):
    HX[i,qubits]=1
for i,qubits in enumerate(Z_stabilizers):
    HZ[i,qubits]=1


#pure errors ensure , the ith pure error flips the ith stabilizer and no other stabilizer.
pure_X_error_qubits=[6,0,7,2]
pure_X_errors=[]
for q in pure_X_error_qubits:
    C=np.zeros(n,dtype=int)
    C[q]=1
    pure_X_errors.append(C)

pure_Z_error_qubits=[0,2,6,8]
pure_Z_errors=[]
for q in pure_Z_error_qubits:
    C=np.zeros(n,dtype=int)
    C[q]=1
    pure_Z_errors.append(C)

#Logical X should anticommute with the logical Z operator. The logical Z operator is a string of Z operators along the vertical direction of the code. The logical X operator is a string of X operators along the horizontal direction of the code.
Logical_Z=np.zeros(n,dtype=int)
Logical_Z[[0,1,2]]=1

#logical X operator is a string of X operators along the horizontal direction of the code.
Logical_X=np.zeros(n,dtype=int)
Logical_X[[0,3,6]]=1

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






