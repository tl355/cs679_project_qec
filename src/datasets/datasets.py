import numpy as np
import torch


class SyndromeDataset(torch.utils.data.Dataset):
    def __init__(self, data_filepath, num_syndromes):
        super().__init__()
        data = np.loadtxt(data_filepath, comments="#", dtype=np.float32, ndmin=2)
        self.inputs = torch.from_numpy(data[:, -(num_syndromes + 1):-1].copy())
        self.labels = torch.from_numpy(data[:, -1].astype(np.int64))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]


def create_dataloaders(trainfile, testfile, num_syndromes, batch_size=100):
    """
    Reads the provided train and test filepaths and creates the dataloaders.
    """
    train_data = SyndromeDataset(trainfile, num_syndromes)
    test_data = SyndromeDataset(testfile, num_syndromes)

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_dataloader, test_dataloader


if __name__ == "__main__":
    train_filepath = "data/dist_3/generated_code_capacity_data/train_data/cnn_d3_X_p_0.17_train.txt"
    test_filepath = "data/dist_3/generated_code_capacity_data/test_data/cnn_d3_X_p_0.17_test.txt"

    train_dl, test_dl = create_dataloaders(train_filepath, test_filepath, 4)