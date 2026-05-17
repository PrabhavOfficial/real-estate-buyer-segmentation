import pandas as pd
import numpy as np

print("Loading datasets...")

clients = pd.read_csv("data/clients.csv")
properties = pd.read_csv("data/properties.csv")

print("\nClients Dataset")
print(clients.head())

print("\nProperties Dataset")
print(properties.head())

print("\nClients Shape:", clients.shape)
print("Properties Shape:", properties.shape)

# =========================
# DATA CLEANING
# =========================

print("\nCleaning Data...")

# Remove duplicates

clients.drop_duplicates(inplace=True)
properties.drop_duplicates(inplace=True)

# Check missing values

print("\nMissing Values in Clients Dataset")
print(clients.isnull().sum())

print("\nMissing Values in Properties Dataset")
print(properties.isnull().sum())

# =========================
# DATE CONVERSION
# =========================

clients['date_of_birth'] = pd.to_datetime(
    clients['date_of_birth'],
    errors='coerce'
)

properties['transaction_date'] = pd.to_datetime(
    properties['transaction_date'],
    errors='coerce'
)

# =========================
# AGE FEATURE
# =========================

current_year = 2025

clients['Age'] = current_year - clients['date_of_birth'].dt.year

print("\nAge Feature Created Successfully")

# =========================
# CLEAN SALE PRICE
# =========================

properties['sale_price'] = (
    properties['sale_price']
    .replace('[\\$,]', '', regex=True)
    .astype(float)
)

print("\nSale Price Cleaned Successfully")

# =========================
# MERGE DATASETS
# =========================

merged_df = pd.merge(
    clients,
    properties,
    left_on='client_id',
    right_on='client_ref',
    how='inner'
)

print("\nMerged Dataset Shape:", merged_df.shape)

print("\nMerged Dataset Preview")
print(merged_df.head())

# =========================
# FEATURE SELECTION
# =========================

features = merged_df[[
    'client_type',
    'gender',
    'country',
    'region',
    'acquisition_purpose',
    'loan_applied',
    'referral_channel',
    'satisfaction_score',
    'Age',
    'sale_price'
]]

print("\nSelected Features")
print(features.head())

# =========================
# ONE HOT ENCODING
# =========================

encoded_df = pd.get_dummies(
    features,
    drop_first=True
)

print("\nEncoded Dataset Shape:", encoded_df.shape)

# =========================
# FEATURE SCALING
# =========================

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# =========================
# HANDLE MISSING VALUES
# =========================

encoded_df = encoded_df.fillna(0)

print("\nMissing Values Handled")

scaled_data = scaler.fit_transform(encoded_df)

print("\nFeature Scaling Completed")

# =========================
# K-MEANS CLUSTERING
# =========================

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

print("\nRunning K-Means Clustering...")

# =========================
# ELBOW METHOD
# =========================

inertia = []

K_range = range(1, 11)

for k in K_range:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(scaled_data)

    inertia.append(kmeans.inertia_)

# =========================
# ELBOW GRAPH
# =========================

plt.figure(figsize=(8,5))

plt.plot(K_range, inertia, marker='o')

plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')

plt.title('Elbow Method For Optimal Clusters')

plt.savefig('elbow_method.png')

plt.show()

print("\nElbow Method Graph Saved")

# =========================
# FINAL MODEL
# =========================

optimal_clusters = 4

kmeans = KMeans(
    n_clusters=optimal_clusters,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(scaled_data)

# Add cluster column

merged_df['Cluster'] = clusters

print("\nClusters Added Successfully")

print(merged_df[['client_id', 'Cluster']].head())

# =========================
# CLUSTER ANALYSIS
# =========================

print("\nCluster Distribution")

print(merged_df['Cluster'].value_counts())

# =========================
# CLUSTER SUMMARY
# =========================

cluster_summary = merged_df.groupby('Cluster')[[
    'Age',
    'sale_price',
    'satisfaction_score'
]].mean()

print("\nCluster Summary")

print(cluster_summary)

# =========================
# CLUSTER NAMES
# =========================

cluster_names = {
    0: 'Global Investors',
    1: 'First-Time Buyers',
    2: 'Corporate Buyers',
    3: 'Luxury Investors'
}

merged_df['Buyer_Segment'] = merged_df['Cluster'].map(cluster_names)

print("\nBuyer Segments Created")

print(
    merged_df[
        ['client_id', 'Cluster', 'Buyer_Segment']
    ].head()
)

# =========================
# SAVE FINAL DATASET
# =========================

merged_df.to_csv(
    'buyer_segments.csv',
    index=False
)

print("\nFinal Segmented Dataset Saved")