import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_3/) are found
from pathlib import Path
from surface_code import n, HX, HZ, Logical_X, Logical_Z, pure_X_errors, pure_Z_errors
from data_gen_depolarizing import split_depolarizing_dataset



#For depolarizing noise at d=5 the syndrome has 24 bits (12 from X errors, 12 from Z errors),
#so there are 2^24=16777216 possible syndromes, and 4 logical classes (0=I, 1=X, 2=Z, 3=Y).

NUM_SYNDROMES=2**24
NUM_LOGICAL_CLASSES=4

def syndrome_to_index(syndrome):
    index=0
    for i in range(len(syndrome)):
        index+=syndrome[i]*2**(len(syndrome)-1-i)
    return int(index)

def syndromes_to_indices(syndromes):
    powers=2**np.arange(syndromes.shape[1]-1,-1,-1)
    return syndromes@powers

def build_plut(syndromes_train, logical_labels_train):
    counts=np.zeros((NUM_SYNDROMES,NUM_LOGICAL_CLASSES),dtype=int)
    np.add.at(counts,(syndromes_to_indices(syndromes_train),logical_labels_train),1)
    return counts


if __name__ == "__main__":
    p_train=[0.158]
    p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist()
    base_dir=Path("data/dist_5/generated_depolarizing_data")

    filename=base_dir/"train_data"/f"cnn_d5_depolarizing_p_{p_train[0]}_train.txt"
    train_data= np.loadtxt(filename,dtype=int)
    errors_X_train,errors_Z_train,syndromes_train,logical_labels_train=split_depolarizing_dataset(train_data)
    counts=build_plut(syndromes_train, logical_labels_train)
    print("PLUT shape:", counts.shape)
    #syndromes never seen in training default to class 0 (argmax of all zeros)
    print("Syndromes never seen in training:", int(np.sum(counts.sum(axis=1)==0)))
    plut=np.argmax(counts,axis=1)
    print("PLUT (predicted logical class for each of the 2**24 syndromes):\n", plut)

    pure_X_matrix=np.array(pure_X_errors,dtype=int)
    pure_Z_matrix=np.array(pure_Z_errors,dtype=int)

    LER_pluts=[]
    for p_val in p_test:
        test_filename=base_dir/"test_data"/f"cnn_d5_depolarizing_p_{p_val}_test.txt"
        test_data= np.loadtxt(test_filename,dtype=int)
        errors_X_test,errors_Z_test,syndromes_test,logical_labels_test=split_depolarizing_dataset(test_data)

        logical_pred=plut[syndromes_to_indices(syndromes_test)]

        #Full correction = pure error correction from the syndrome + logical flip when the PLUT predicts a logical error
        #class 1 (X) and 3 (Y) -> residual has a logical X, cancel it with Logical_X on the X correction
        #class 2 (Z) and 3 (Y) -> residual has a logical Z, cancel it with Logical_Z on the Z correction
        corr_X=(syndromes_test[:,:12]@pure_X_matrix)%2
        corr_Z=(syndromes_test[:,12:]@pure_Z_matrix)%2
        flip_X=np.isin(logical_pred,[1,3])
        flip_Z=np.isin(logical_pred,[2,3])
        corr_X=(corr_X+np.outer(flip_X,Logical_X))%2
        corr_Z=(corr_Z+np.outer(flip_Z,Logical_Z))%2

        residual_X=(errors_X_test+corr_X)%2
        residual_Z=(errors_Z_test+corr_Z)%2

        assert np.all((residual_X @ HZ.T) % 2 == 0)
        assert np.all((residual_Z @ HX.T) % 2 == 0)
        print("All residual syndromes are zero")

        logical_x = (residual_X @ Logical_Z) % 2
        logical_z = (residual_Z @ Logical_X) % 2
        logical_errors = (logical_x | logical_z)
        LER = np.mean(logical_errors)
        print(f"PLUT Logical Error Rate for p={p_val}:", LER)
        LER_pluts.append(LER)

    print("The LERs for PLUTs:", LER_pluts,"for p values",p_test)
    np.savetxt(base_dir/"PLUT_LERs.txt", np.column_stack((p_test, LER_pluts)), header="p LER", fmt="%0.5f")
