import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_3/) are found
from surface_code import HZ, Logical_X, Logical_Z, boundary_pure_X_errors
from data_gen_code_cap import split_dataset


#Look-up table (PLUT) as in Varsamopoulos et al. 2017: for each syndrome it stores the most likely logical class (0=I, 1=X) in the training set.
#For d=3 code capacity noise the syndrome has 4 bits, so there are 2^4=16 possible syndromes and the table covers all of them (100% in the paper).
#A syndrome that never occurred in training decodes to the identity class.
NUM_SYNDROMES=2**4
NUM_LOGICAL_CLASSES=2

def syndromes_to_indices(syndromes):
    powers=2**np.arange(syndromes.shape[1]-1,-1,-1)
    return syndromes@powers

def build_plut(syndromes_train, logical_labels_train):
    counts=np.zeros((NUM_SYNDROMES,NUM_LOGICAL_CLASSES),dtype=int)
    np.add.at(counts,(syndromes_to_indices(syndromes_train),logical_labels_train),1)
    return np.argmax(counts,axis=1)


if __name__ == "__main__":
    p_train=0.17
    p_test = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist()
    base_dir=Path("data/dist_3/generated_code_capacity_data")

    train_data=np.loadtxt(base_dir/"train_data"/f"cnn_d3_X_p_{p_train}_train.txt.gz",dtype=int)
    _,syndromes_train,logical_labels_train=split_dataset(train_data)
    plut=build_plut(syndromes_train, logical_labels_train)

    LER_pluts=[]
    for p_val in p_test:
        test_data=np.loadtxt(base_dir/"test_data"/f"cnn_d3_X_p_{p_val}_test.txt.gz",dtype=int)
        errors,syndromes,_=split_dataset(test_data)
        logical_pred=plut[syndromes_to_indices(syndromes)]

        #Full correction = pure error from the syndrome + Logical_X when the table predicts a logical error
        corr=(syndromes@boundary_pure_X_errors+np.outer(logical_pred==1,Logical_X))%2
        residual=(errors+corr)%2
        assert np.all((residual @ HZ.T) % 2 == 0)

        LER = np.mean((residual @ Logical_Z) % 2)
        print(f"PLUT Logical Error Rate for p={p_val}:", LER)
        LER_pluts.append(LER)

    np.savetxt(base_dir/"PLUT_LERs.txt", np.column_stack((p_test, LER_pluts)), header="p LER", fmt="%0.5f")
