import os
os.environ["JOBLIB_START_METHOD"] = "spawn"  #intitialize krr ithe
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

#basic packages import kele
import pandas as pd   
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")  # errornikala

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, silhouette_score
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from imblearn.over_sampling import RandomOverSampler

import tensorflow as tf   #packages for DL
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GRU, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import ast


#Dataset load krna

print("dataset imported")
df = pd.read_csv('borg_traces_data/cleaned_borg_traces_data.csv',nrows=5000)
df = df[df['time'] != 0]
df = df.sort_values(by='time').reset_index(drop=True)
df['time'] = (df['time'] - df['time'].min()) / 1e9  # ns to sec basic ops


#Clean & Extract features

def extract_cpus(val):
    if isinstance(val, str):
        try: return ast.literal_eval(val).get('cpus', 0.0)
        except: return 0.0
    elif isinstance(val, dict): return val.get('cpus', 0.0)
    return 0.0

def safe_numeric(val):
    try: return float(val)
    except: return 0.0

print("Cleaning Done")
df['average_usage'] = df['average_usage'].apply(extract_cpus)
df['maximum_usage'] = df['maximum_usage'].apply(extract_cpus)
df['assigned_memory'] = df['assigned_memory'].apply(safe_numeric)
df['page_cache_memory'] = df['page_cache_memory'].apply(safe_numeric)
df['cycles_per_instruction'] = df['cycles_per_instruction'].apply(safe_numeric)
df['memory_accesses_per_instruction'] = df['memory_accesses_per_instruction'].apply(safe_numeric)
df['resource_cpus'] = df['resource_cpus'].apply(safe_numeric)
df['resource_memory'] = df['resource_memory'].apply(safe_numeric)

# Synthetic scaling
df['resource_cpus_scaled'] = df['resource_cpus'] * 50 + 5

features = [
    'maximum_usage', 'assigned_memory', 'page_cache_memory',
    'cycles_per_instruction', 'memory_accesses_per_instruction',
    'resource_cpus_scaled', 'resource_memory'
]

df_model = df[features].apply(pd.to_numeric, errors='coerce').dropna(axis=1, how='all')
imputer = SimpleImputer(strategy='mean')
X_imputed = imputer.fit_transform(df_model)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# ⿣ KMeans (understanding data)

print("KMeans - Data Understading")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)
df['kmeans_cluster'] = kmeans_labels

print(f"Silhouette Score: {silhouette_score(X_scaled, kmeans_labels):.3f}")

pca = PCA(n_components=2).fit_transform(X_scaled)
plt.figure(figsize=(8, 5))
sns.scatterplot(x=pca[:,0], y=pca[:,1], hue=kmeans_labels, palette="Set1")
plt.title("KMeans Clusters (PCA)")
plt.show()



# (for MLP + GRU)

threshold = df['resource_cpus_scaled'].quantile(0.9)  # top 10%
df['overload'] = (df['resource_cpus_scaled'] > threshold).astype(int)
print(df['overload'].value_counts())


# MLP:Overload classification


# REMOVE the leak feature
features_no_leak = [f for f in features if f != 'resource_cpus_scaled']

df_model_no_leak = df[features_no_leak].apply(pd.to_numeric, errors='coerce').dropna(axis=1, how='all')
X_imputed_no_leak = imputer.fit_transform(df_model_no_leak)
X_scaled_no_leak = scaler.fit_transform(X_imputed_no_leak)

X = X_scaled_no_leak
y = df['overload']

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_preds, all_targets = [], []

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    print(f"[FOLD {fold+1}]")

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    ros = RandomOverSampler(random_state=42)
    X_bal, y_bal = ros.fit_resample(X_train, y_train)

    mlp = MLPClassifier(hidden_layer_sizes=(256, 128, 64),
                        activation='relu',
                        max_iter=300,
                        early_stopping=True,
                        random_state=42)

    mlp.fit(X_bal, y_bal)
    y_pred = mlp.predict(X_test)

    all_preds.extend(y_pred)
    all_targets.extend(y_test)

    print(classification_report(y_test, y_pred))

print("\nMLP EVALUATION")
print(classification_report(all_targets, all_preds))

# GRU: Workload Forecasting

print("[INFO] Preparing GRU for workload forecasting...")


y_regression = df['resource_cpus_scaled']

# Prepare data for GRU
df['time'] = pd.to_datetime(df['time'], unit='s')
df_sorted = df.sort_values(['instance_index', 'time']).reset_index(drop=True)

sequence_features = [
    'average_usage', 'maximum_usage', 'assigned_memory', 'page_cache_memory',
    'cycles_per_instruction', 'memory_accesses_per_instruction',
    'resource_cpus_scaled', 'resource_memory'
]

seq_length = 10
X_seq, y_seq = [], []

for _, group in df_sorted.groupby('instance_index'):
    group = group[sequence_features + ['resource_cpus_scaled']].fillna(0).reset_index(drop=True).values
    for i in range(len(group) - seq_length):
        X_seq.append(group[i:i+seq_length, :-1])  # Sequence of features
        y_seq.append(group[i+seq_length, -1])

X_seq = np.array(X_seq, dtype=np.float32)
y_seq = np.array(y_seq, dtype=np.float32)

X_train_seq, X_test_seq, y_train_seq, y_test_seq = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

def build_gru(input_shape):
    inputs = Input(shape=input_shape)
    x = GRU(64)(inputs)
    x = Dropout(0.3)(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1)(x)  # Prediction
    return Model(inputs, outputs)

gru = build_gru(X_train_seq.shape[1:])
gru.compile(optimizer=Adam(0.001), loss='mean_squared_error', metrics=['mae'])

early = EarlyStopping(patience=5, restore_best_weights=True)

# Train the GRU model
gru.fit(X_train_seq, y_train_seq, validation_split=0.2, epochs=30, batch_size=64, callbacks=[early], verbose=2)

# Evaluate the model
loss, mae = gru.evaluate(X_test_seq, y_test_seq, verbose=0)
print(f"[RESULT] GRU Test MAE: {mae:.4f}")

# Make predictions with GRU
y_pred_seq = gru.predict(X_test_seq)

# Visual check for Predicted vs Actual (Workload Prediction)
plt.figure(figsize=(12, 6))
plt.plot(y_test_seq[:100], label='True')
plt.plot(y_pred_seq[:100], label='Predicted')
plt.title("GRU: Workload Forecasting (True vs Predicted)")
plt.legend()
plt.show()


# Calculate R² Score for Regression Performance
from sklearn.metrics import r2_score
gru_r2 = r2_score(y_test_seq, y_pred_seq)
print(f"GRU R² Score: {gru_r2:.4f}")


# Evaluation Mode 2: Simulated Scheduling

print("[Simulating environment for comparing ML vs RR vs FCFS vs Greedy")

# Use a sample for simulation
df_sim = df_model.copy()
df_sim['overload'] = df['overload'].values
sample_df = df_sim.sample(n=1000, random_state=42).reset_index(drop=True)
sample_jobs = scaler.transform(imputer.transform(sample_df[features_no_leak]))

# Constants
NUM_NODES = 10
NODE_CAPACITY = 50  # Max allowed capacity before overload

# Schedulers
def round_robin(jobs, pointer):
    assignments = []
    for _ in jobs:
        assignments.append(pointer)
        pointer = (pointer + 1) % NUM_NODES
    return assignments, pointer

def fcfs(jobs):
    return [i % NUM_NODES for i in range(len(jobs))]

def greedy(jobs, node_loads):
    assignments = []
    for job in jobs:
        node = np.argmin(node_loads)
        assignments.append(node)
        node_loads[node] += job
    return assignments, node_loads

def ml_scheduler(jobs, model, job_loads):
    overload_probs = model.predict_proba(jobs)[:, 1]
    node_loads = np.zeros(NUM_NODES)
    assignments = []

    for prob, load in zip(overload_probs, job_loads):
        if prob < 0.5:
            node = np.argmin(node_loads)  # Favor low load node
        else:
            node = np.random.randint(0, NUM_NODES)  # random
        assignments.append(node)
        node_loads[node] += load
    return assignments

# Simulate assignments
job_loads = sample_jobs[:, 0] * 50 + 5  # approximate CPU demand

rr_pointer = 0
greedy_node_loads = [0] * NUM_NODES

sample_df['rr_node'], rr_pointer = round_robin(sample_jobs, rr_pointer)
sample_df['fcfs_node'] = fcfs(sample_jobs)
sample_df['greedy_node'], _ = greedy(job_loads, greedy_node_loads)
sample_df['ml_node'] = ml_scheduler(sample_jobs, mlp, job_loads)

# Overload detection
def simulate_overloads(assignments, job_loads):
    node_caps = [0] * NUM_NODES
    overloads = []
    for node, load in zip(assignments, job_loads):
        node_caps[node] += load
        overloads.append(int(node_caps[node] > NODE_CAPACITY))
    return overloads

sample_df['rr_overload'] = simulate_overloads(sample_df['rr_node'], job_loads)
sample_df['fcfs_overload'] = simulate_overloads(sample_df['fcfs_node'], job_loads)
sample_df['greedy_overload'] = simulate_overloads(sample_df['greedy_node'], job_loads)
sample_df['ml_overload'] = simulate_overloads(sample_df['ml_node'], job_loads)

# Comparison of results
total = len(sample_df)
for method in ['rr', 'fcfs', 'greedy', 'ml']:
    overloads = sample_df[f'{method}_overload'].sum()
    print(f"[{method.upper()}] Overloads: {overloads}/{total} ({100 * overloads / total:.2f}%)")

overload_counts = {
    "RR": sample_df['rr_overload'].sum(),
    "FCFS": sample_df['fcfs_overload'].sum(),
    "Greedy": sample_df['greedy_overload'].sum(),
    "ML": sample_df['ml_overload'].sum()
}

plt.figure(figsize=(8, 5))
sns.barplot(x=list(overload_counts.keys()), y=list(overload_counts.values()), palette="Set2")
plt.ylabel("Number of Overloads")
plt.title("Overloads by Scheduling Strategy (Simulated)")
plt.show()
