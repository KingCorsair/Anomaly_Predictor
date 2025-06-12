
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import numpy as np
import sys
from sklearn.metrics import log_loss
from tqdm import tqdm as tqdm  # use this to track time for training loop
import argparse
import json

parser = argparse.ArgumentParser()
parser.add_argument("-comp", type=int, default=5, nargs='+', help="Choose number of components")
parser.add_argument("-ifestim", type=int, default=100, nargs='+', help="IFOREST estimators, default 100")
parser.add_argument("-ifcontam", type=float, default=0.1, nargs='+', help="IFOREST contamination rate, default 0.1")
parser.add_argument("-knneighbor", type=int, default=5, nargs='+', help="KNN neighbors, default 5")
parser.add_argument("-lofneighbor", type=int, default=20, nargs='+', help="LOF neighbors, default 20")
parser.add_argument("-lofcontam", type=float, default=0.1, nargs='+', help="LOF Contamination Rate, default 0.1")
parser.add_argument("-ocsvm", type=float, default=0.1, nargs='+', help="OCSVM Contamination Rate, default 0.1")
parser.add_argument("-save", type=bool, default=False, help="Save an anomaly matrix with specific values")

args = parser.parse_args()
components = args.comp
n_estim = args.ifestim
ifcontam = args.ifcontam
knneighbors = args.knneighbor
lofneighbor = args.lofneighbor
lofcontam = args.lofcontam
ocsvmcontam = args.ocsvm
save = args.save

if type(n_estim == int):
    n_estim = [n_estim]

if type(ifcontam == float):
    ifcontam = [ifcontam]

if type(knneighbors == int):
    knneighbors = [knneighbors]

if type(lofneighbor == int):
    lofneighbor = [lofneighbor]

if type(lofcontam == float):
    lofcontam = [lofcontam]

if type(ocsvmcontam == float):
    ocsvmcontam = [ocsvmcontam]

if type(components == int):
    components = [components]

print(f"PCA Components: {components}\n IForest Estimators: {n_estim}\nIForest Contamination Rate: {ifcontam}\nKNN Neighbors: {knneighbors}\nLOF Neighbors: {lofneighbor}\nLOF Contamination Rate: {lofcontam}\nOCSVM Nu: {ocsvmcontam}\n")

# sys.exit()
def run_models(train_data, test_data, labels, 
               IFOREST=False, KNN=False, LOF=False, OCSVM=False,
               n_estimators=100, iforest_contam=0.1,
               knn_neighbors=5,
               lof_neighbors=20, lof_contam=0.1,
               ocsvm_nu=0.1):

    scaler = StandardScaler()

    if IFOREST:
        print("*****RUNNING IFOREST*****")
        model = IsolationForest(n_estimators=n_estimators, 
                                contamination=iforest_contam, 
                                random_state=42)
        model.fit(train_data)
        scores = model.decision_function(test_data)

    elif KNN:
        print("*****RUNNING KNN*****")
        model = NearestNeighbors(n_neighbors=knn_neighbors)
        model.fit(train_data)
        dists, _ = model.kneighbors(test_data)
        scores = -dists.mean(axis=1)  # negative distance: higher = more normal

    elif LOF:
        print("*****RUNNING LOF*****")
        model = LocalOutlierFactor(n_neighbors=lof_neighbors, 
                                   contamination=lof_contam, 
                                   novelty=True)
        model.fit(train_data)
        scores = model.decision_function(test_data)

    elif OCSVM:
        print("*****RUNNING OCSVM*****")
        model = OneClassSVM(kernel='rbf', 
                            nu=ocsvm_nu, 
                            gamma='scale')
        model.fit(train_data)
        scores = model.decision_function(test_data)

    else:
        raise ValueError("At least one model flag must be set to True.")

    scores = scaler.fit_transform(scores.reshape(-1, 1)).flatten()
    preds = (scores > 0).astype(int)
    return log_loss(labels, preds)

if __name__ == "__main__":

    IFOREST_accuracy = {}
    LOF_accuracy = {}
    KNN_accuracy = {}
    OCSVM_accuracy = {}
    labels = np.load("labels.npy")

    for component in components:
        train_data = np.load(f"PCA_train_{component}_components.npy")
        test_data = np.load(f"PCA_test_{component}_components.npy")

        for estim in n_estim:
            for contam in ifcontam:
                key = f"comp_{component}_estim_{estim}_contam_{contam}"
                loss = run_models(train_data, test_data, labels=labels, IFOREST=True, n_estimators=estim, iforest_contam=contam)
                IFOREST_accuracy[key] = loss
        
        for lofn in lofneighbor:
            for lofc in lofcontam:
                key = f"comp_{component}_lofn_{lofn}_lofc_{lofc}"
                loss = run_models(train_data, test_data, labels=labels, LOF=True, lof_neighbors=lofn, lof_contam=lofc)
                LOF_accuracy[key] = loss
            
        for kneigh in knneighbors:
            key = f"comp_{component}_kneighbors_{kneigh}"
            loss = run_models(train_data, test_data, labels=labels, KNN=True, knn_neighbors=kneigh)
            KNN_accuracy[key] = loss
        
        for ocont in ocsvmcontam:
            key = f"comp_{component}_ocsvmnu_{ocont}"
            loss = run_models(train_data, test_data, labels=labels, OCSVM=True, ocsvm_nu=ocont)
            OCSVM_accuracy[key] = loss

    results = {
        "KNN":KNN_accuracy,
        "LOF":LOF_accuracy,
        "KNN":KNN_accuracy,
        "OCSVM":OCSVM_accuracy
    }

    with open("model_loss_results.json", "w") as f:
        json.dump(results, f, indent=4)
    
    print(results)

    if(save):
        np.save(f"AnomalyMatrix{components[0]}.py")