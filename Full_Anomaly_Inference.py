import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
import torch.optim as optim
import os
from tqdm import tqdm as tqdm  # use this to track time for training loop
import argparse
from sklearn.model_selection import StratifiedShuffleSplit
from functions import extract_labels, create_windows, DETTEST, lin_model, calculate_f1

torch.manual_seed(1000)
np.random.seed(1000)


parser = argparse.ArgumentParser()
parser.add_argument("-bsize", type=int, default=20, help="Batch size for dataloaders, default is 20")
parser.add_argument("-wsize", type=int, default=20, help="Window size to choose, default is 20")
parser.add_argument("-psize", type=int, default=5, help="Prediction window size, default is 5")
parser.add_argument("-epoch", type=int, default=10, help="Epochs for loop, default is 10")
parser.add_argument("-thresh", type=float, default=0.5, help="Treshold for F1 score, default is 0.5")

args = parser.parse_args()
batch_size = args.bsize
window_size = args.wsize
pred_size = args.psize
epochs = args.epoch
threshold = args.thresh

assert batch_size>0, "Batch Size must be positive"
assert window_size>0, "Window Size must be positive"
assert pred_size>0, "Prediction Window Size must be positive"
assert epochs>0, "Epochs must be positive"
assert threshold>0, "Threshold must be positive"

print(f"Batch Size = {batch_size}\nWindow Size: {window_size}\nPrediction Window Size: {pred_size}\nEpochs: {epochs}\nConfidence Threshold: {threshold}")

if __name__ == "__main__":
    # Run Locally
    # path_to_folder = "/Users/sribhavsrivatsa/Documents/AnomalyDetection/"
    
    losses = []

    test_label = "./ServerMachineDataset/test_label/"
    test = "./ServerMachineDataset/test/"

    file_names = os.listdir(test)  # get all the train files

    Y = extract_labels(test_label, file_names)
    X = np.load("anomaly_matrix.npy")


    X_pred, Y_pred = create_windows(X, Y, window_size, pred_size)

    # Check how this works, integrate into create windows
    # Flatten labels across pred windows
    flat_labels = (Y_pred.max(axis=1) > 0).astype(int)  # Window is anomalous if any timestep is anomalous
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.9, random_state=42)
    for train_idx, test_idx in split.split(X_pred, flat_labels):
        anomaly_matrix_train = X_pred[train_idx]
        Y_train = Y_pred[train_idx]
        anomaly_matrix_test = X_pred[test_idx]
        Y_test = Y_pred[test_idx]

    # break_point = int(0.1*X_pred.shape[0])
    # anomaly_matrix_train = X_pred[:break_point, :]
    # Y_train = Y_pred[:break_point]
    # anomaly_matrix_test = X_pred[break_point:, :]
    # Y_test = Y_pred[break_point:]



    # print(np.unique(Y_train, return_counts=True))
    # print(np.unique(Y_test, return_counts=True))
    # sys.exit()

    detection_train = DETTEST(anomaly_matrix_train, Y_train)
    traindataloader = DataLoader(detection_train, batch_size=batch_size)

    detection_test = DETTEST(anomaly_matrix_test, Y_test)
    testdataloader = DataLoader(detection_test, batch_size=batch_size)

    print(f"total unique counts:\nTrain: {np.unique(Y_train, return_counts=True)}\nTest: {np.unique(Y_test, return_counts=True)}")

    # sys.exit()

    model = lin_model(
        in_layers=anomaly_matrix_train.shape[1] * anomaly_matrix_train.shape[2],
        layer_1=100,
        layer_2=250,
        layer_3=500,
        layer_4=250,
        layer_5=pred_size
        )

    # LossFunc = nn.CrossEntropyLoss()
    # Assumes binary labels. Breaks if problem is multiclass or labels are integers
    num_neg = (Y==0).sum()
    num_pos = (Y==1).sum()
    LossFunc = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([num_neg/num_pos]))


    # LossFunc = nn.BCELoss(weight=(num_pos/(num_pos+num_neg)))
    #############################################################################
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer)

    # x, y = next(iter(traindataloader))
    # out = model(x)
    # print(f"x: {x.size()} \ny: {y.size()} \nout: {out.size()}")
    # sys.exit()
    # Training loop

    for epoch in range(epochs):
        epoch_loss = 0
        num_batch = 0

        for batch in tqdm(traindataloader):
            data, label = batch  # Extract input (past window) and output (future window)

            # print(data.shape)  # What is the original shape?

            # Reshape data to match model input
            #data = data.view(data.shape[0], data.shape[2])  # Shape: (batch_size, 4)
            # print(data.shape)
            # Forward pass (make predictions)
            out = model(data)  # Shape: (batch_size, num_classes) → (50, 4)

            # num_classes = out.shape[1]  # Get number of classes
            # label = torch.clamp(label, 0, num_classes - 1)  # Ensure valid class indices

            # print(out.shape)
            # print(label.shape)
            # Compute loss
            label = label.float()
            # print(out, label)
            loss = LossFunc(out, label)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batch += 1
        scheduler.step(loss)

        # Store epoch loss
        losses.append(epoch_loss/num_batch)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss/num_batch:.4f}")



    x, y = next(iter(traindataloader))
    x, y = detection_train[10619]
    x = x.unsqueeze(0)
    print(model(x), y)

    f1_nn = calculate_f1(model, testdataloader, threshold=threshold, epochs=epochs, window_size=window_size)
    print(f"F1 Score (Neural Network): {f1_nn:.4f}")

