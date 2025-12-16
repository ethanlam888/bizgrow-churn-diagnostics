#%%
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt

# %%
# 1. Load Data
df_customers = pd.read_csv('../data/dataset1.csv')
df_usage_q1q2 = pd.read_csv('../data/dataset2a for q1 q2.csv')
df_usage_q3q4 = pd.read_csv('../data/dataset2b for q3 q4.csv')
df_tickets = pd.read_csv('../data/dataset3.csv')

# %%
df_usage_q3q4.head()

#%%
# --- CLEANING DATASET 1 (Customers) ---
# Fix corrupted company size buckets
size_map = {
    '10-Jan': '1-10',
    'Nov-50': '11-50'
}
df_customers['company_size_bucket'] = df_customers['company_size_bucket'].replace(size_map)

# Fill missing industry
df_customers['industry'] = df_customers['industry'].fillna('Unknown')

# Convert dates
df_customers['contract_start_date'] = pd.to_datetime(df_customers['contract_start_date'])
df_customers['contract_end_date'] = pd.to_datetime(df_customers['contract_end_date'])

# --- CLEANING DATASET 2 (Usage) ---
# Merge datasets
df_usage = pd.concat([df_usage_q1q2, df_usage_q3q4], ignore_index=True)

# Convert dates
df_usage['date'] = pd.to_datetime(df_usage['date'])

# Handle EU Corruption (Imputation Strategy)
# We sort by customer and date to ensure ffill works chronologically
df_usage = df_usage.sort_values(['customer_id', 'date'])

# FIX: Use .ffill() instead of fillna(method='ffill')
df_usage['logins'] = df_usage['logins'].ffill()
df_usage['feature_events'] = df_usage['feature_events'].ffill()
df_usage['session_minutes'] = df_usage['session_minutes'].ffill()

# --- CLEANING DATASET 3 (Tickets) ---
df_tickets['created_at'] = pd.to_datetime(df_tickets['created_at'])

print("Cleaning Complete. No warnings.")
# %%

