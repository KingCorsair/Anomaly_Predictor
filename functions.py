from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import sys
import torch.optim as optim
from sklearn.metrics import f1_score
import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm as tqdm  # use this to track time for training loop

# Run Locally
# path_to_folder = "/Users/sribhavsrivatsa/Documents/AnomalyDetection/"
train = "./ServerMachineDataset/train/"
test_label = "./ServerMachineDataset/test_label/"
test = "./ServerMachineDataset/test/"

def load_data(file_path, label=True):
    # Load data
    data = pd.read_csv(file_path)
    data_values = data.values

    if label:
        # If we have labels, then return normally as is
        return data_values
    else:
        # Normalize data
        scaler = StandardScaler()
        normalized_data = scaler.fit_transform(data_values)
    return normalized_data
###############

def extract_labels(base, file_names):
    labels = []
    # Extract labels first
    for file in file_names:
        label = load_data(file_path = base+file, 
                          label = True)
        labels.extend(label)
    return np.array(labels)
###########

def create_windows(data, labels, window_size, prediction_step):
    x, y = data.shape[0], data.shape[1]
    inputs = []
    outputs = []
    for i in range(x - window_size - prediction_step + 1):  # for each row
        inputs.append(data[i:i + window_size])
        outputs.append(labels[i+window_size: i+window_size+prediction_step])
    return np.array(inputs), np.array(outputs)
##########

class DETTEST(Dataset):
    def __init__(self, anom_matrix, Y, pred_step=4):
        self.data = anom_matrix
        self.labels = Y

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        datapoint = torch.Tensor(self.data[idx]).flatten()
        # This assumes that label is already in the correct shape. We need to add checks.
        label = torch.tensor(self.labels[idx]).flatten()  # TAKE MEAN OF ALL 4 SCORES
        return datapoint, label

###########

class lin_model(nn.Module):
    def __init__(self, in_layers, layer_1, layer_2, layer_3, layer_4, layer_5):
        super().__init__()
        self.network = nn.Sequential(
        nn.Linear(in_layers, layer_1),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(layer_1, layer_2),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(layer_2, layer_3),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(layer_3, layer_4),
        nn.ReLU(),
        nn.Linear(layer_4, layer_5),
        # nn.Sigmoid()
        )

    # def __init__(self, in_layers, layer_1, layer_2, layer_3):
    #     super().__init__()
    #     self.network = nn.Sequential(
    #     nn.Linear(in_layers, layer_1),
    #     nn.ReLU(),
    #     nn.Linear(layer_1, layer_2),
    #     nn.ReLU(),
    #     nn.Linear(layer_2, layer_3),
    #     nn.ReLU(),
    #     nn.Softmax(dim=1)
    #     )

    def forward(self, x):
        # x = x.view(x.shape[0], -1) # Input is of shape (Batch size, steps, 4) -> Reshape to (Batch size, steps * 4)
        # Essentially go from 50 , 1000 , 4 -> 50, 4000
        return self.network(x)

####################

# Function to calculate F1 Score
def calculate_f1(model, dataloader, threshold=0.1, epochs=10, window_size=10):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader):
            data, label = batch
            preds = model(data).cpu().numpy()
            preds = (preds >= threshold).astype(int)

            all_preds.append(preds)
            all_labels.append(label.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0).flatten()
    all_labels = np.concatenate(all_labels, axis=0).flatten()
    gen_confusion_matr(all_preds=all_preds, all_labels=all_labels, epochs=epochs, window_size=window_size)
    print("Unique Classes in True Labels:", np.unique(all_labels))
    print("Unique Classes in Predictions:", np.unique(all_preds))

    f1 = f1_score(all_labels, all_preds, average='macro')
    return f1

def gen_confusion_matr(all_preds, all_labels, epochs, window_size):
    cm = confusion_matrix(all_preds, all_labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    # plt.show()
    plt.savefig(f"confusion_matrix_{epochs}_{window_size}.png")
#################

def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    pt = torch.exp(-bce)
    return (alpha * (1 - pt) ** gamma * bce).mean()

#################

def F1Score(preds, targets, eps=1e-8):
    TP = ((preds==1)&(targets==1)).sum()
    FP = ((preds==1)&(targets==0)).sum()
    FN = ((preds==0)&(targets==1)).sum()

    precision = TP / (TP+FP+eps)
    recall = TP/ (TP+FN+eps)

    f1 = 2*precision*recall/(precision+recall+eps)
    return f1
