import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_3/) are found
import pymatching
from pathlib import Path
from surface_code import n,HX,HZ,Logical_X,Logical_Z
from data_gen_depolarizing import split_depolarizing_dataset


#MWPM for depolarizing noise: X and Z errors are decoded independently.
#A qubit has an X component with probability 2p/3 (X or Y), and the same for Z,
#so the matching weights use q=2p/3, not p.

def build_matching(H, q):
    matching=pymatching.Matching.from_check_matrix(H,weights=np.log((1-q)/q))
    matching.ensure_num_fault_ids(n)
    return matching


if __name__ == "__main__":

    p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist()
    p_train=[0.155]
    #p_train=[0.15,0.1525,0.155,0.1575]
    #p_test=[]
    p=p_test+p_train
    LERs=[]
    for p_val in p:
        print(f"Running MWPM decoder for p={p_val}")
        filename=Path(f"data/dist_7/generated_depolarizing_data/test_data/cnn_d7_depolarizing_p_{p_val}_test.txt")
        data= np.loadtxt(filename,dtype=int)
        errors_X,errors_Z,syndromes,logical_labels=split_depolarizing_dataset(data)
        syndromes_Z=syndromes[:,:24]
        syndromes_X=syndromes[:,24:]

        #constructing the matching decoders
        q=2*p_val/3
        matching_X=build_matching(HZ,q) #decodes X errors
        matching_Z=build_matching(HX,q) #decodes Z errors
        corr_X=matching_X.decode_batch(syndromes_Z)
        corr_Z=matching_Z.decode_batch(syndromes_X)
        residual_X=(errors_X+corr_X)%2
        residual_Z=(errors_Z+corr_Z)%2

        #checking that the residual errors have zero syndrome
        assert np.all((residual_X @ HZ.T) % 2 == 0)
        assert np.all((residual_Z @ HX.T) % 2 == 0)
        print("All residual syndromes are zero")

        #a logical error happens if the residual flips either logical qubit component
        logical_x = (residual_X @ Logical_Z) % 2
        logical_z = (residual_Z @ Logical_X) % 2
        logical_errors = (logical_x | logical_z)
        LER = np.mean(logical_errors)
        LERs.append(LER)
        print(f"MWPM Logical Error Rate for p={p_val}:", LER)

    print("MWPM Logical Error Rates for all p values:", LERs)
    np.savetxt("data/dist_7/generated_depolarizing_data/MWPM_LERs.txt", np.column_stack((p, LERs)), header="p LER", fmt="%0.5f")