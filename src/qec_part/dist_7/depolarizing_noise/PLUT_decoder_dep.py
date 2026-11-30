import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_7/) are found
from surface_code import HX, HZ, Logical_X, Logical_Z, boundary_pure_X_errors, boundary_pure_Z_errors
from data_gen_depolarizing import split_depolarizing_dataset


#Look-up table (PLUT) as in Varsamopoulos et al. 2017: it stores the most likely logical class (0=I, 1=X, 2=Z, 3=Y) of every syndrome seen in training.
#For d=7 depolarizing noise the syndrome has 48 bits (2^48 possible syndromes), so the table is sparse: only the ~10^6 syndromes of the training set are stored,
#about the size of the paper's table (3e-7% of 2^48). A syndrome outside the table decodes to the identity class, i.e. to the pure error alone.
NUM_LOGICAL_CLASSES=4

def syndromes_to_indices(syndromes):
    powers=2**np.arange(syndromes.shape[1]-1,-1,-1)
    return syndromes@powers

def build_plut(syndromes_train, logical_labels_train):
    keys,inverse=np.unique(syndromes_to_indices(syndromes_train),return_inverse=True)
    counts=np.zeros((len(keys),NUM_LOGICAL_CLASSES),dtype=int)
    np.add.at(counts,(inverse,logical_labels_train),1)
    return keys,np.argmax(counts,axis=1)

def lookup_plut(keys, plut, indices):
    pos=np.clip(np.searchsorted(keys,indices),0,len(keys)-1)
    return np.where(keys[pos]==indices,plut[pos],0) #syndromes not in the table default to class 0


if __name__ == "__main__":
    p_train=0.155
    p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist()
    base_dir=Path("data/dist_7/generated_depolarizing_data")

    train_data=np.loadtxt(base_dir/"train_data"/f"cnn_d7_depolarizing_p_{p_train}_train.txt.gz",dtype=int)
    _,_,syndromes_train,logical_labels_train=split_depolarizing_dataset(train_data)
    keys,plut=build_plut(syndromes_train, logical_labels_train)

    LER_pluts=[]
    for p_val in p_test:
        test_data=np.loadtxt(base_dir/"test_data"/f"cnn_d7_depolarizing_p_{p_val}_test.txt.gz",dtype=int)
        errors_X,errors_Z,syndromes,_=split_depolarizing_dataset(test_data)
        logical_pred=lookup_plut(keys,plut,syndromes_to_indices(syndromes))

        #Full correction = pure error from the syndrome + a logical flip when the table predicts a logical error
        #class 1 (X) and 3 (Y) -> residual has a logical X, cancel it with Logical_X on the X correction
        #class 2 (Z) and 3 (Y) -> residual has a logical Z, cancel it with Logical_Z on the Z correction
        corr_X=(syndromes[:,:24]@boundary_pure_X_errors+np.outer(np.isin(logical_pred,[1,3]),Logical_X))%2
        corr_Z=(syndromes[:,24:]@boundary_pure_Z_errors+np.outer(np.isin(logical_pred,[2,3]),Logical_Z))%2
        residual_X=(errors_X+corr_X)%2
        residual_Z=(errors_Z+corr_Z)%2

        assert np.all((residual_X @ HZ.T) % 2 == 0)
        assert np.all((residual_Z @ HX.T) % 2 == 0)

        #a logical error happens if the residual flips either logical qubit component
        LER = np.mean(((residual_X @ Logical_Z) % 2) | ((residual_Z @ Logical_X) % 2))
        print(f"PLUT Logical Error Rate for p={p_val}:", LER)
        LER_pluts.append(LER)

    np.savetxt(base_dir/"PLUT_LERs.txt", np.column_stack((p_test, LER_pluts)), header="p LER", fmt="%0.5f")
