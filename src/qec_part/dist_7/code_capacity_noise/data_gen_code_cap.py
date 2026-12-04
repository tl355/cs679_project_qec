import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  #so surface_code and noise (in dist_7/) are found
from surface_code import n,HX, HZ, boundary_pure_X_errors, boundary_pure_Z_errors, Logical_X, Logical_Z,simple_decoder
from noise import sample_code_capacity_errors

N_DATA_QUBITS=49
N_SYNDROME_BITS=24
COLUMNS = (" ".join(f"e{i}" for i in range(N_DATA_QUBITS)) + " "
           + " ".join(f"s{i}" for i in range(N_SYNDROME_BITS)) + " logical_label")

def generate_sample(p,error_type, rng):
    error=sample_code_capacity_errors(p, n, rng)

    if error_type == "X":
        H=HZ
        pure_errors=boundary_pure_X_errors
        logical=Logical_Z

    elif error_type == "Z":
        H=HX
        pure_errors=boundary_pure_Z_errors
        logical=Logical_X

    else:
        raise ValueError("Invalid error type. Must be 'X' or 'Z'.")

    syndrome=H@error%2
    correction=simple_decoder(syndrome, pure_errors)
    residual_error=(error+correction)%2
    logical_label=logical@residual_error%2 #1 if the residual error is a logical error
    return error,syndrome,logical_label

def generate_dataset(p,error_type, N, rng):
    errors=[]
    syndromes=[]
    labels=[]

    for _ in range(N):
        error,syndrome,logical_label=generate_sample(p,error_type, rng)
        errors.append(error)
        syndromes.append(syndrome)
        labels.append(logical_label)
    return np.array(errors,dtype=np.uint8),np.array(syndromes,dtype=np.uint8),np.array(labels,dtype=np.uint8)


def split_dataset(data):
    #Split a loaded dataset array into (errors, syndromes, logical_labels)
    errors=data[:,:N_DATA_QUBITS]
    syndromes=data[:,N_DATA_QUBITS:N_DATA_QUBITS+N_SYNDROME_BITS]
    logical_labels=data[:,N_DATA_QUBITS+N_SYNDROME_BITS]
    return errors,syndromes,logical_labels

def save_dataset(output_dir, filename, p, seed, errors, syndromes, logical_labels):
    data=np.column_stack((errors, syndromes, logical_labels))
    output_dir.mkdir(parents=True, exist_ok=True)
    header = f"Distance: 7 | Noise: X-only | p: {p} | Seed: {seed}\n" + COLUMNS
    np.savetxt(output_dir / filename, data, fmt='%d', header=header) #a .gz filename gives gzip-compressed text, which np.loadtxt reads directly
    print(f"Saved {output_dir / filename} {data.shape} | logical error rate of the simple decoder: {np.mean(logical_labels):.4f}")


if __name__ == "__main__":
    seed_train=42
    seed_test=43
    rng_train = np.random.default_rng(seed_train)
    rng_test = np.random.default_rng(seed_test)
    error_type = "X"
    N = 1000000
    p_train=0.1375
    p_test = np.round(np.arange(0.05, 0.1101, 0.0025), 4).tolist() + [p_train] #physical error rates to reproduce the plot of the paper for d=7
    base_dir=Path("data/dist_7/generated_code_capacity_data")

    errors,syndromes,logical_labels = generate_dataset(p_train, error_type, N, rng_train)
    save_dataset(base_dir/"train_data", f"cnn_d7_X_p_{p_train}_train.txt.gz", p_train, seed_train, errors, syndromes, logical_labels)

    for p_val in p_test:
        errors,syndromes,logical_labels = generate_dataset(p_val, error_type, N, rng_test)
        save_dataset(base_dir/"test_data", f"cnn_d7_X_p_{p_val}_test.txt.gz", p_val, seed_test, errors, syndromes, logical_labels)
