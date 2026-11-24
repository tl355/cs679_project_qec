import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_3/) are found
from pathlib import Path
from surface_code import n, HZ, Logical_X, Logical_Z,pure_X_errors
from data_gen_code_cap import split_dataset



#For d=5, we have 2^12=4096 possible syndromes. 

def syndrome_to_index(syndrome):
    index=0
    for i in range(len(syndrome)):
        index+=syndrome[i]*2**(len(syndrome)-1-i)
    return int(index)

def build_plut(syndromes_train, logical_labels_train):
    num_syndromes=2**syndromes_train.shape[1]  #2^12=4096 for d=5
    counts=np.zeros((num_syndromes,2),dtype=int)
    for i in range(len(syndromes_train)):
        syndrome=syndromes_train[i]
        logical_label=logical_labels_train[i]
        index=syndrome_to_index(syndrome)
        counts[index,logical_label]+=1
    return counts


if __name__ == "__main__":
    p_train=[0.148]
    p_test = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist()
    filename=Path(f"data/dist_5/generated_code_capacity_data/train_data/cnn_d5_X_p_{p_train[0]}_train.txt")
    train_data= np.loadtxt(filename,dtype=int)
    errors_train,syndromes_train,logical_labels_train=split_dataset(train_data)
    counts=build_plut(syndromes_train, logical_labels_train)
    print("PLUT shape:", counts.shape)
    print("PLUT:\n", counts)
    plut=np.argmax(counts,axis=1)
    print("PLUT:\n", plut)  

    LER_pluts=[]
    for p_val in p_test:
        test_filename=Path(f"data/dist_5/generated_code_capacity_data/test_data/cnn_d5_X_p_{p_val}_test.txt")
        test_data= np.loadtxt(test_filename,dtype=int)
        errors_test,syndromes_test,logical_labels_test=split_dataset(test_data)

        logical_pred=[]
        for syndrome in syndromes_test:
            prediction=plut[syndrome_to_index(syndrome)]
            logical_pred.append(prediction)
        logical_pred=np.array(logical_pred,dtype=int)

        #Full correction = pure error correction from the syndrome + logical X flip when the PLUT predicts a logical error
        pure_errors_matrix=np.array(pure_X_errors,dtype=int)
        corr_simple=(syndromes_test@pure_errors_matrix)%2
        corr_plut=corr_simple.copy()
        for i in range(len(logical_pred)):
            if logical_pred[i]==1:
                corr_plut[i]=(corr_simple[i]+Logical_X)%2
        residual_errors=(errors_test+corr_plut)%2

        residual_syndromes = (residual_errors @ HZ.T) % 2

        assert np.all(residual_syndromes == 0)
        print("All residual syndromes are zero")
        logical_errors = (residual_errors @ Logical_Z) % 2
        LER = np.mean(logical_errors)
        print("PLUT Logical Error Rate:", LER)
        LER_pluts.append(LER)

    print("The LERs for PLUTs:", LER_pluts,"for p values",p_test)
    np.savetxt("data/dist_5/generated_code_capacity_data/PLUT_LERs.txt", np.column_stack((p_test, LER_pluts)), header="p LER", fmt="%0.5f")

