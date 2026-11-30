import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_5/) are found
import pymatching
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
    p_train=0.158
    p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist() + [p_train]
    base_dir=Path("data/dist_5/generated_depolarizing_data/test_data") #MWPM ignores the logical labels, only errors and syndromes are used

    LERs=[]
    for p_val in p_test:
        data=np.loadtxt(base_dir/f"cnn_d5_depolarizing_p_{p_val}_test.txt.gz",dtype=int)
        errors_X,errors_Z,syndromes,_=split_depolarizing_dataset(data)

        q=2*p_val/3
        corr_X=build_matching(HZ,q).decode_batch(syndromes[:,:12]) #decodes X errors
        corr_Z=build_matching(HX,q).decode_batch(syndromes[:,12:]) #decodes Z errors
        residual_X=(errors_X+corr_X)%2
        residual_Z=(errors_Z+corr_Z)%2

        assert np.all((residual_X @ HZ.T) % 2 == 0)
        assert np.all((residual_Z @ HX.T) % 2 == 0)

        #a logical error happens if the residual flips either logical qubit component
        LER = np.mean(((residual_X @ Logical_Z) % 2) | ((residual_Z @ Logical_X) % 2))
        LERs.append(LER)
        print(f"MWPM Logical Error Rate for p={p_val}:", LER)

    np.savetxt("data/dist_5/generated_depolarizing_data/MWPM_LERs.txt", np.column_stack((p_test, LERs)), header="p LER", fmt="%0.5f")
