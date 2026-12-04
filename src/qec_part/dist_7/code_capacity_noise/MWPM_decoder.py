import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_7/) are found
import pymatching
from surface_code import n,HZ,Logical_Z
from data_gen_code_cap import split_dataset


if __name__ == "__main__":
    p_train=0.1375
    p_test = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist() + [p_train]
    base_dir=Path("data/dist_7/generated_code_capacity_data")

    LERs=[]
    for p_val in p_test:
        data=np.loadtxt(base_dir/"test_data"/f"cnn_d7_X_p_{p_val}_test.txt.gz",dtype=int)
        errors,syndromes,_=split_dataset(data)

        matching=pymatching.Matching.from_check_matrix(HZ,weights=np.log((1-p_val)/p_val))
        matching.ensure_num_fault_ids(n)
        residual=(errors+matching.decode_batch(syndromes))%2
        assert np.all((residual @ HZ.T) % 2 == 0)

        LER = np.mean((residual @ Logical_Z) % 2)
        LERs.append(LER)
        print(f"MWPM Logical Error Rate for p={p_val}:", LER)

    np.savetxt(base_dir/"MWPM_LERs.txt", np.column_stack((p_test, LERs)), header="p LER", fmt="%0.5f")
