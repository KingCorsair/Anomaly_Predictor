from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np
import pandas as pd
import sys
from sklearn.metrics import f1_score
import os
from tqdm import tqdm as tqdm  # use this to track time for training loop
from sklearn.decomposition import PCA
import argparse

# Run on Drive
# train = "/content/drive/MyDrive/ServerMachineDataset/train/"
# test_label = "/content/drive/MyDrive/ServerMachineDataset/test_label/"
# test = "/content/drive/MyDrive/ServerMachineDataset/test/"

# Run Locally
# path_to_folder = "/Users/sribhavsrivatsa/Documents/AnomalyDetection/"
train = "./ServerMachineDataset/train/"
test_label = "./ServerMachineDataset/test_label/"
test = "./ServerMachineDataset/test/"


parser = argparse.ArgumentParser()
parser.add_argument("-comp", type=int, default=5, help="Choose number of components")

args = parser.parse_args()
components = args.comp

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

def extract_labels(base, file_names):
    labels = []
    # Extract labels first
    for file in file_names:
        label = load_data(file_path = base+file, 
                          label = True)
        labels.extend(label)
    return np.array(labels)


def principal_component_analysis(train_base, test_base, file_names, components=5):
    Train = []
    Test = []
    scaler = StandardScaler()
    for file in tqdm(file_names):
        train_data = scaler.fit_transform(load_data(train_base + file))
        test_data = scaler.fit_transform(load_data(test_base + file))
        Train.extend(train_data)
        Test.extend(test_data)

    Train = np.array(Train)
    Test = np.array(Test)
    pca = PCA(n_components=components)
    train_fitted = pca.fit_transform(Train)
    test_fitted = pca.fit_transform(Test)
    return train_fitted, test_fitted

if __name__ == "__main__":
    file_names = os.listdir(test)  # get all the train files
    Y = extract_labels(test_label, file_names)
    train_data, test_data = principal_component_analysis(train, test, file_names, components=components)
    print(train_data.shape, test_data.shape)
    np.save(f"PCA_train_{components}_components.npy", train_data)
    np.save(f"PCA_test_{components}_components.npy", test_data)
    # np.save("labels.npy", Y)