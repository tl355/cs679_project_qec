import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_3/) are found
import pymatching
from pathlib import Path
from surface_code import n,HZ,Logical_Z
from data_gen_code_cap import split_dataset



if __name__ == "__main__":
    p_test = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist()
    p_train=[0.148]
    #p_test=[]
    #p_train=[0.14,0.143,0.146,0.149]
    p=p_test+p_train #physical error rates
    LERs=[]
    for p_val in p:
        print(f"Running MWPM decoder for p={p_val}")
        filename=Path(f"data/dist_5/generated_code_capacity_data/test_data/cnn_d5_X_p_{p_val}_test.txt")
        data= np.loadtxt(filename,dtype=int)
        errors_test,syndromes_test,logical_labels_test=split_dataset(data)

        #constructing the matching decoder
        matching= pymatching.Matching.from_check_matrix(HZ,weights=np.log((1-p_val)/p_val))
        matching.ensure_num_fault_ids(n)
        corr_mwpm=matching.decode_batch(syndromes_test)
        residual_errors=(errors_test+corr_mwpm)%2
        #checking that the residual errors have zero syndrome
        residual_syndromes = (residual_errors @ HZ.T) % 2
        assert np.all(residual_syndromes == 0)
        print("All residual syndromes are zero")
        logical_errors = (residual_errors @ Logical_Z) % 2
        LER = np.mean(logical_errors)
        LERs.append(LER)
        print(f"MWPM Logical Error Rate for p={p_val}:", LER)

    print("MWPM Logical Error Rates for all p values:", LERs)
    np.savetxt("data/dist_5/generated_code_capacity_data/MWPM_LERs.txt", np.column_stack((p, LERs)), header="p LER", fmt="%0.5f")

    