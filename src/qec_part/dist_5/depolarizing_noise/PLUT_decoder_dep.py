import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_5/) are found
from surface_code import HX, HZ, Logical_X, Logical_Z, boundary_pure_X_errors, boundary_pure_Z_errors
from data_gen_depolarizing import split_depolarizing_dataset


#Partial look-up table (PLUT) as in Varsamopoulos et al. 2017: it stores the most likely logical class (0=I, 1=X, 2=Z, 3=Y)
#for the most frequent training syndromes only (0.98% of all 2^24 possible syndromes for d=5 depolarizing noise).
#A syndrome outside the table decodes to the identity class, i.e. to the pure error alone.
NUM_SYNDROMES=2**24
NUM_LOGICAL_CLASSES=4
TABLE_SIZE=int(round(0.0098*NUM_SYNDROMES)) #164417 entries

def syndromes_to_indices(syndromes):
    powers=2**np.arange(syndromes.shape[1]-1,-1,-1)
    return syndromes@powers

def build_plut(syndromes_train, logical_labels_train):
    counts=np.zeros((NUM_SYNDROMES,NUM_LOGICAL_CLASSES),dtype=int)
    np.add.at(counts,(syndromes_to_indices(syndromes_train),logical_labels_train),1)
    most_frequent=np.lexsort((np.arange(NUM_SYNDROMES),-counts.sum(axis=1)))[:TABLE_SIZE] #ties broken by syndrome index
    plut=np.zeros(NUM_SYNDROMES,dtype=int)
    plut[most_frequent]=np.argmax(counts[most_frequent],axis=1)
    return plut


if __name__ == "__main__":
    p_train=0.158
    p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist()
    base_dir=Path("data/dist_5/generated_depolarizing_data")

    train_data=np.loadtxt(base_dir/"train_data"/f"cnn_d5_depolarizing_p_{p_train}_train.txt.gz",dtype=int)
    _,_,syndromes_train,logical_labels_train=split_depolarizing_dataset(train_data)
    plut=build_plut(syndromes_train, logical_labels_train)

    LER_pluts=[]
    for p_val in p_test:
        test_data=np.loadtxt(base_dir/"test_data"/f"cnn_d5_depolarizing_p_{p_val}_test.txt.gz",dtype=int)
        errors_X,errors_Z,syndromes,_=split_depolarizing_dataset(test_data)
        logical_pred=plut[syndromes_to_indices(syndromes)]

        #Full correction = pure error from the syndrome + a logical flip when the table predicts a logical error
        #class 1 (X) and 3 (Y) -> residual has a logical X, cancel it with Logical_X on the X correction
        #class 2 (Z) and 3 (Y) -> residual has a logical Z, cancel it with Logical_Z on the Z correction
        corr_X=(syndromes[:,:12]@boundary_pure_X_errors+np.outer(np.isin(logical_pred,[1,3]),Logical_X))%2
        corr_Z=(syndromes[:,12:]@boundary_pure_Z_errors+np.outer(np.isin(logical_pred,[2,3]),Logical_Z))%2
        residual_X=(errors_X+corr_X)%2
        residual_Z=(errors_Z+corr_Z)%2

        assert np.all((residual_X @ HZ.T) % 2 == 0)
        assert np.all((residual_Z @ HX.T) % 2 == 0)

        #a logical error happens if the residual flips either logical qubit component
        LER = np.mean(((residual_X @ Logical_Z) % 2) | ((residual_Z @ Logical_X) % 2))
        print(f"PLUT Logical Error Rate for p={p_val}:", LER)
        LER_pluts.append(LER)

    np.savetxt("data/dist_5/generated_depolarizing_data/PLUT_LERs.txt", np.column_stack((p_test, LER_pluts)), header="p LER", fmt="%0.5f")
