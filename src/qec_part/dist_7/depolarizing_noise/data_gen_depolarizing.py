import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_3/) are found
from pathlib import Path
from noise import sample_depolarizing_errors
from surface_code import n,HX,HZ,Logical_Z,Logical_X,pure_X_errors,pure_Z_errors,simple_decoder

N_DATA_QUBITS=49
N_SYNDROME_BITS=48

def generate_depolarizing_sample(p,rng):
    error_X, error_Z= sample_depolarizing_errors(p,n,rng)
    syndrome_Z= (HZ@error_X)%2 #syndrome Z is due to X error and viceversa
    syndrome_X=(HX@error_Z)%2
    syndrome=np.concatenate((syndrome_Z,syndrome_X))


    corr_X=simple_decoder(syndrome_Z,pure_X_errors)
    corr_Z=simple_decoder(syndrome_X,pure_Z_errors)

    residual_X=(error_X+corr_X)%2
    residual_Z=(error_Z+corr_Z)%2

    assert np.all((HZ@residual_X)%2==0)
    assert np.all((HX@residual_Z)%2==0)

    logical_x=(residual_X@Logical_Z)%2
    logical_z=(residual_Z@Logical_X)%2

    if logical_x==0 and logical_z==0:
        logical_label=0 #Logical I
    elif logical_x==1 and logical_z==0:
        logical_label=1 #Logical X
    elif logical_x==0 and logical_z==1:
        logical_label=2 #Logical_Z
    else:
        logical_label=3 #Logical Y

    return error_X,error_Z,syndrome,logical_label


def generate_depolarizing_dataset(N, p, rng):
    errors_X = np.zeros((N, n), dtype=int)
    errors_Z = np.zeros((N, n), dtype=int)
    syndromes = np.zeros((N, N_SYNDROME_BITS), dtype=int)
    logical_labels = np.zeros(N, dtype=int)

    for i in range(N):
        error_X, error_Z, syndrome, logical_label = generate_depolarizing_sample(p, rng)
        errors_X[i] = error_X
        errors_Z[i] = error_Z
        syndromes[i] = syndrome
        logical_labels[i] = logical_label

    return errors_X,errors_Z,syndromes, logical_labels




#Column layout of the saved dataset: [errors_X | errors_Z | syndromes | logical_label]
#syndromes = [syndrome_Z (24 bits, from X errors) | syndrome_X (24 bits, from Z errors)]



HEADER_COLUMNS = (
    " ".join(f"eX{i}" for i in range(N_DATA_QUBITS)) + " "
    + " ".join(f"eZ{i}" for i in range(N_DATA_QUBITS)) + " "
    + " ".join(f"sZ{i}" for i in range(N_SYNDROME_BITS//2)) + " "
    + " ".join(f"sX{i}" for i in range(N_SYNDROME_BITS//2)) + " logical_label"
)

def split_depolarizing_dataset(data):
    #Split a loaded dataset array into (errors_X, errors_Z, syndromes, logical_labels)
    errors_X=data[:,:N_DATA_QUBITS]
    errors_Z=data[:,N_DATA_QUBITS:2*N_DATA_QUBITS]
    syndromes=data[:,2*N_DATA_QUBITS:2*N_DATA_QUBITS+N_SYNDROME_BITS]
    logical_labels=data[:,2*N_DATA_QUBITS+N_SYNDROME_BITS]
    return errors_X,errors_Z,syndromes,logical_labels

def save_dataset(output_dir, filename, p, seed, errors_X, errors_Z, syndromes, logical_labels):
    data=np.column_stack((errors_X, errors_Z, syndromes, logical_labels))
    output_dir.mkdir(parents=True, exist_ok=True)
    header = (
        f"Distance: 7 | Noise: depolarizing | p: {p} | Seed: {seed}\n"
        + HEADER_COLUMNS
    )
    np.savetxt(output_dir / filename, data, fmt='%d', header=header)
    print("data shape:", data.shape)
    print(f"Dataset saved successfully for p={p} at {output_dir / filename}")


if __name__ == "__main__":

    seed_train=42
    seed_test=43
    rng_train = np.random.default_rng(seed_train)
    rng_test = np.random.default_rng(seed_test)
    N = 1000000
    p_train=[0.155]
    #p_train=[0.15,0.1525,0.155,0.1575]
    #p_test=[]
    p_test = np.round(np.arange(0.07, 0.1501, 0.0025), 4).tolist() #physical error rates
    base_dir=Path("data/dist_7/generated_depolarizing_data")

    #generating train data
    errors_X,errors_Z,syndromes,logical_labels = generate_depolarizing_dataset(N, p_train[0], rng_train)
    print("Generated train dataset shapes:", syndromes.shape, logical_labels.shape)
    print("label frequencies (I,X,Z,Y):", np.bincount(logical_labels,minlength=4)/N)
    save_dataset(base_dir/"train_data", f"cnn_d7_depolarizing_p_{p_train[0]}_train.txt",
                 p_train[0], seed_train, errors_X, errors_Z, syndromes, logical_labels)

    #generating test data
    p_test_all = p_test + p_train 
    for p_val in p_test_all:
        errors_X,errors_Z,syndromes,logical_labels = generate_depolarizing_dataset(N, p_val, rng_test)
        print("Generated test dataset shapes:", syndromes.shape, logical_labels.shape)
        print("label frequencies (I,X,Z,Y):", np.bincount(logical_labels,minlength=4)/N)
        save_dataset(base_dir/"test_data", f"cnn_d7_depolarizing_p_{p_val}_test.txt",
                     p_val, seed_test, errors_X, errors_Z, syndromes, logical_labels)
