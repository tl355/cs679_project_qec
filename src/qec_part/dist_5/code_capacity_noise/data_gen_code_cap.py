import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_3/) are found
from surface_code import n,HX, HZ, pure_X_errors, pure_Z_errors, Logical_X, Logical_Z,simple_decoder
from noise import sample_code_capacity_errors
from pathlib import Path
N_DATA_QUBITS=25
N_SYNDROME_BITS=12
COLUMNS = (" ".join(f"e{i}" for i in range(N_DATA_QUBITS)) + " "
           + " ".join(f"s{i}" for i in range(N_SYNDROME_BITS)) + " logical_label")

def generate_sample(p,error_type, rng,return_error=False):
    error=sample_code_capacity_errors(p, n, rng)

    if error_type == "X":
        H=HZ
        pure_errors=pure_X_errors
        logical=Logical_Z

    elif error_type == "Z":
        H=HX
        pure_errors=pure_Z_errors
        logical=Logical_X

    else:
        raise ValueError("Invalid error type. Must be 'X' or 'Z'.")

    #Computing the syndrome
    syndrome=H@error%2
    #computing the correction using the simple decoder
    correction=simple_decoder(syndrome, pure_errors)
    #computing the residual error after correction
    residual_error=(error+correction)%2
    #computing the logical label of the residual error
    logical_label=logical@residual_error%2
    if return_error:
        return error,syndrome,logical_label
    else:
        return syndrome,logical_label

def generate_dataset(p,error_type, N, rng, return_error=False):
    errors=[]
    syndromes=[]
    labels=[]

    for _ in range(N):
        error,syndrome,logical_label=generate_sample(p,error_type, rng, return_error=True)
        errors.append(error)
        syndromes.append(syndrome)
        labels.append(logical_label)
    errors=np.array(errors,dtype=np.uint8)
    syndromes=np.array(syndromes,dtype=np.uint8)
    logical_labels=np.array(labels,dtype=np.uint8)
    if return_error:
        return errors,syndromes,logical_labels
    else:
        return syndromes,logical_labels



def split_dataset(data):
    #Split a loaded dataset array into (errors, syndromes, logical_labels)
    errors=data[:,:N_DATA_QUBITS]
    syndromes=data[:,N_DATA_QUBITS:N_DATA_QUBITS+N_SYNDROME_BITS]
    logical_labels=data[:,N_DATA_QUBITS+N_SYNDROME_BITS]
    return errors,syndromes,logical_labels


if __name__ == "__main__":

    seed_train=42
    seed_test=43
    rng_train = np.random.default_rng(seed_train)
    rng_test = np.random.default_rng(seed_test)
    error_type = "X"  
    N = 1000000 
    #p_train=[0.14,0.143,0.146,0.149]
    p_train=[0.148] 
    #p_test=[]
    p_test = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist() #physical error rates to reproduce the plot 6 of the paper for d=5

    #generating train data
    errors_train,syndromes_train, logical_labels_train = generate_dataset(p_train[0], error_type, N, rng_train, return_error=True)
    print("Generated train dataset shapes:", syndromes_train.shape, logical_labels_train.shape)
    print("logical train error rate:", np.mean(logical_labels_train))
    data_train=np.column_stack((errors_train, syndromes_train, logical_labels_train))
    print("data shape:", data_train.shape)
    output_dir =Path("data/dist_5/generated_code_capacity_data/train_data")
    output_dir.mkdir(parents=True, exist_ok=True)
    header = (
        f"Distance: 5 | Noise: X-only | p: {p_train[0]} | Seed: {seed_train}\n" +
        COLUMNS
    )
    np.savetxt(output_dir / f"cnn_d5_X_p_{p_train[0]}_train.txt",
            data_train,
            fmt='%d',
            header=header)

    print(f"Dataset saved succesfully for p={p_train[0]} at {output_dir / f'cnn_d5_X_p_{p_train[0]}_train.txt'}")


    #generating test data
    p_test_all = p_test + p_train #test p values, plus the training p at the end
    for p_val in p_test_all:
        errors_test,syndromes_test, logical_labels_test = generate_dataset(p_val, error_type, N, rng_test, return_error=True)
        print("Generated test dataset shapes:", syndromes_test.shape, logical_labels_test.shape)
        print("logical test error rate:", np.mean(logical_labels_test))


        data_test=np.column_stack((errors_test, syndromes_test, logical_labels_test))
        print("data shape:", data_test.shape)
        output_dir =Path("data/dist_5/generated_code_capacity_data/test_data")
        output_dir.mkdir(parents=True, exist_ok=True)
        header = (
            f"Distance: 5 | Noise: X-only | p: {p_val} | Seed: {seed_test}\n" +
            COLUMNS
        )
        np.savetxt(output_dir / f"cnn_d5_X_p_{p_val}_test.txt",
                data_test,
                fmt='%d',
                header=header)

        print(f"Dataset saved succesfully for p={p_val} at {output_dir / f'cnn_d5_X_p_{p_val}_test.txt'}")
