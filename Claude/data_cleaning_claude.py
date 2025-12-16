#%%
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import re

# %%
# 1. Load Data
df_customers = pd.read_csv('../data/dataset1.csv')
df_usage_q1q2 = pd.read_csv('../data/dataset2a for q1 q2.csv')
df_usage_q3q4 = pd.read_csv('../data/dataset2b for q3 q4.csv')
df_tickets = pd.read_csv('../data/dataset3.csv')
# %%
# ==============================================================================
# DATASET 1: CUSTOMER DATA - ENHANCED CLEANING
# ==============================================================================

print("=" * 80)
print("CLEANING DATASET 1: CUSTOMER DATA")
print("=" * 80)

# Fix corrupted company size buckets
size_map = {
    '10-Jan': '1-10',
    'Nov-50': '11-50'
}
df_customers['company_size_bucket'] = df_customers['company_size_bucket'].replace(size_map)
print(f"✓ Fixed Excel date corruption in company_size_bucket")

# REVISED: Track missing industry as a flag BEFORE filling
df_customers['industry_missing'] = df_customers['industry'].isna()
print(f"✓ Created 'industry_missing' flag: {df_customers['industry_missing'].sum()} records ({df_customers['industry_missing'].mean()*100:.1f}%)")

# Fill missing industry with 'Unknown' (but keep the flag for analysis)
df_customers['industry'] = df_customers['industry'].fillna('Unknown')

# Convert dates
df_customers['contract_start_date'] = pd.to_datetime(df_customers['contract_start_date'])
df_customers['contract_end_date'] = pd.to_datetime(df_customers['contract_end_date'])
print(f"✓ Converted contract dates to datetime")

# NEW: Create time-based features
df_customers['contract_duration_days'] = (
    df_customers['contract_end_date'] - df_customers['contract_start_date']
).dt.days

df_customers['acquisition_quarter'] = df_customers['contract_start_date'].dt.to_period('Q')
df_customers['acquisition_month'] = df_customers['contract_start_date'].dt.to_period('M')

print(f"✓ Created contract_duration_days feature")
print(f"✓ Created acquisition_quarter and acquisition_month features")

# NEW: Sanity checks
invalid_dates = df_customers[df_customers['contract_end_date'] < df_customers['contract_start_date']]
if len(invalid_dates) > 0:
    print(f"⚠️  WARNING: {len(invalid_dates)} records have end_date before start_date")
else:
    print(f"✓ Date sanity check passed: All end dates >= start dates")

#%%
# ==============================================================================
# DATASET 2: USAGE LOGS - REVISED EU CORRUPTION HANDLING
# ==============================================================================

print("\n" + "=" * 80)
print("CLEANING DATASET 2: USAGE LOGS")
print("=" * 80)

# Merge datasets
df_usage = pd.concat([df_usage_q1q2, df_usage_q3q4], ignore_index=True)
print(f"✓ Merged Q1-Q2 and Q3-Q4 usage logs: {len(df_usage):,} total records")

# Convert dates
df_usage['date'] = pd.to_datetime(df_usage['date'])
print(f"✓ Converted dates to datetime")

# Sort by customer and date for proper chronological analysis
df_usage = df_usage.sort_values(['customer_id', 'date']).reset_index(drop=True)
print(f"✓ Sorted by customer_id and date")

# REVISED: Merge with customer data to get region information for EU corruption flagging
df_usage = df_usage.merge(
    df_customers[['customer_id', 'region', 'is_eu']], 
    on='customer_id', 
    how='left'
)
print(f"✓ Merged with customer data to get region information")

# Check for any customers in usage but not in customer master
missing_region = df_usage['region'].isna().sum()
if missing_region > 0:
    print(f"⚠️  WARNING: {missing_region} usage records have no matching customer (region is null)")

# REVISED: Flag EU September corruption
# The problem states "European server logs are corrupted for September"
df_usage['is_eu_sept_corrupted'] = (
    (df_usage['is_eu'] == 1) & 
    (df_usage['date'].dt.month == 9) &
    (df_usage['logins'].isna() | df_usage['feature_events'].isna() | df_usage['session_minutes'].isna())
)

corrupted_count = df_usage['is_eu_sept_corrupted'].sum()
total_eu_sept = ((df_usage['is_eu'] == 1) & (df_usage['date'].dt.month == 9)).sum()
print(f"✓ Flagged EU September corrupted records: {corrupted_count:,} out of {total_eu_sept:,} EU September records")

# DECISION POINT: Forward fill for now, but keep flag for separate analysis
# This allows us to compare "with imputation" vs "excluding corrupted data"
df_usage['logins'] = df_usage.groupby('customer_id')['logins'].ffill()
df_usage['feature_events'] = df_usage.groupby('customer_id')['feature_events'].ffill()
df_usage['session_minutes'] = df_usage.groupby('customer_id')['session_minutes'].ffill()

print(f"✓ Applied forward fill imputation (grouped by customer)")
print(f"⚠️  Note: Corrupted records are flagged for sensitivity analysis")

# NEW: Handle any remaining nulls (e.g., first record for a customer)
remaining_nulls = df_usage[['logins', 'feature_events', 'session_minutes']].isna().sum()
if remaining_nulls.any():
    print(f"⚠️  Remaining nulls after ffill:")
    print(remaining_nulls)
    # Fill remaining with 0 (these are likely customers who never logged in)
    df_usage['logins'] = df_usage['logins'].fillna(0)
    df_usage['feature_events'] = df_usage['feature_events'].fillna(0)
    df_usage['session_minutes'] = df_usage['session_minutes'].fillna(0)
    print(f"✓ Filled remaining nulls with 0 (likely non-users)")

# NEW: Create customer-level usage summary metrics
print("\n" + "-" * 80)
print("Creating customer-level usage metrics...")
print("-" * 80)

# Also create separate metrics EXCLUDING corrupted data for sensitivity analysis
df_usage_clean = df_usage[~df_usage['is_eu_sept_corrupted']].copy()

usage_summary = df_usage.groupby('customer_id').agg({
    'date': 'count',  # Number of active days
    'logins': ['sum', 'mean', 'std'],
    'feature_events': ['sum', 'mean'],
    'session_minutes': ['sum', 'mean'],
    'is_eu_sept_corrupted': 'sum'  # How many corrupted records per customer
}).reset_index()

# Flatten column names
usage_summary.columns = [
    'customer_id', 
    'active_days', 
    'total_logins', 'avg_logins_per_day', 'std_logins',
    'total_feature_events', 'avg_feature_events',
    'total_session_minutes', 'avg_session_minutes',
    'corrupted_records_count'
]

# Create clean metrics (excluding corrupted data)
usage_summary_clean = df_usage_clean.groupby('customer_id').agg({
    'date': 'count',
    'logins': ['sum', 'mean'],
    'session_minutes': 'sum'
}).reset_index()

usage_summary_clean.columns = [
    'customer_id',
    'active_days_clean',
    'total_logins_clean', 'avg_logins_per_day_clean',
    'total_session_minutes_clean'
]

# Merge clean metrics into main summary
usage_summary = usage_summary.merge(usage_summary_clean, on='customer_id', how='left')

# Flag zero-usage customers
usage_summary['never_logged_in'] = usage_summary['total_logins'] == 0
usage_summary['low_engagement'] = usage_summary['avg_logins_per_day'] < 1

print(f"✓ Created usage summary for {len(usage_summary):,} unique customers")
print(f"  - Never logged in: {usage_summary['never_logged_in'].sum():,} customers")
print(f"  - Low engagement (<1 login/day): {usage_summary['low_engagement'].sum():,} customers")

# NEW: Detect outliers (potential bots or data errors)
outlier_threshold = usage_summary['total_logins'].quantile(0.99)
usage_summary['potential_outlier'] = usage_summary['total_logins'] > outlier_threshold
print(f"  - Potential outliers (>99th percentile): {usage_summary['potential_outlier'].sum():,} customers")

#%%
# ==============================================================================
# DATASET 3: SUPPORT TICKETS - ENHANCED TEXT ANALYSIS
# ==============================================================================

print("\n" + "=" * 80)
print("CLEANING DATASET 3: SUPPORT TICKETS")
print("=" * 80)

df_tickets['created_at'] = pd.to_datetime(df_tickets['created_at'])
print(f"✓ Converted created_at to datetime")

# NEW: Extract month/quarter for time-series analysis
df_tickets['ticket_month'] = df_tickets['created_at'].dt.to_period('M')
df_tickets['ticket_quarter'] = df_tickets['created_at'].dt.to_period('Q')

# NEW: The dataset already has 'issue_category' - let's use that!
# But we'll also create our own categorization based on ticket_text for dashboard issues
print(f"✓ Existing issue categories:")
print(df_tickets['issue_category'].value_counts())

# Create specific flags for key issue types
dashboard_texts = {
    "Dashboard loads very slowly during peak hours.",
    "The new dashboard is confusing for my staff."
}

df_tickets['is_dashboard_issue'] = df_tickets['ticket_text'].isin(dashboard_texts)

product_texts = {
    "Inventory sync takes too long to complete.",
    "The reporting page keeps timing out.",
    "Mobile app crashes when I try to view inventory levels.",
    "It's hard to find where to update product SKUs.",
    "Bulk upload flow is not intuitive.",
    "Search results are not clearly sorted."
}

df_tickets['is_product_bug'] = df_tickets['ticket_text'].isin(product_texts)

onboarding_texts = {
    "Sales promised a custom report that doesn't exist.",
    "We expected multi-warehouse support out of the box.",
    "Pricing discussed in the demo does not match our invoice.",
    "We were told onboarding would be fully managed, but it wasn't.",
    "VAT appears to be calculated incorrectly.",
    "We were charged for extra users we don't have.",
    "Our discount was not applied to this renewal.",
    "I need to change our billing email and can't find the option."
}
df_tickets['is_onboarding_issue'] = df_tickets['ticket_text'].isin(onboarding_texts)

print(f"✓ Created issue type flags:")
print(f"  - Dashboard/Performance issues: {df_tickets['is_dashboard_issue'].sum():,}")
print(f"  - Product bugs: {df_tickets['is_product_bug'].sum():,}")
print(f"  - Onboarding issues: {df_tickets['is_onboarding_issue'].sum():,}")

# NEW: Calculate tickets per customer
ticket_summary = df_tickets.groupby('customer_id').agg({
    'ticket_id': 'count',
    'is_dashboard_issue': 'sum',
    'is_product_bug': 'sum',
    'is_onboarding_issue': 'sum',
    'sentiment': 'mean',
    'first_response_hours': 'mean',
    'resolution_hours': 'mean',
    'resolved': 'mean'  # Percentage of tickets resolved
}).reset_index()

ticket_summary.columns = [
    'customer_id', 
    'total_tickets',
    'dashboard_issue_count',
    'product_bug_count',
    'onboarding_issue_count',
    'avg_sentiment',
    'avg_first_response_hours',
    'avg_resolution_hours',
    'resolution_rate'
]

# Flag high-ticket customers
ticket_summary['high_ticket_volume'] = ticket_summary['total_tickets'] > ticket_summary['total_tickets'].quantile(0.75)

# Determine primary complaint type
def get_primary_complaint(row):
    if row['dashboard_issue_count'] > 0:
        return 'Dashboard_Performance'
    elif row['product_bug_count'] > 0:
        return 'Product_Bug'
    elif row['onboarding_issue_count'] > 0:
        return 'Onboarding'
    else:
        return 'Other'

ticket_summary['primary_complaint_type'] = ticket_summary.apply(get_primary_complaint, axis=1)

print(f"\n✓ Created ticket summary for {len(ticket_summary):,} unique customers")
print(f"  - High ticket volume (>75th percentile): {ticket_summary['high_ticket_volume'].sum():,} customers")
print(f"\nPrimary complaint types:")
print(ticket_summary['primary_complaint_type'].value_counts())

# ==============================================================================
# MERGE ALL DATASETS
# ==============================================================================

print("\n" + "=" * 80)
print("MERGING DATASETS")
print("=" * 80)

# Merge usage summary with customers
df_master = df_customers.merge(usage_summary, on='customer_id', how='left')
print(f"✓ Merged customer data with usage summary: {len(df_master):,} records")

# Merge ticket summary
df_master = df_master.merge(ticket_summary, on='customer_id', how='left')
print(f"✓ Merged ticket summary: {len(df_master):,} records")

# Fill nulls for customers with no usage/tickets
usage_cols = ['active_days', 'total_logins', 'avg_logins_per_day', 'std_logins',
              'total_feature_events', 'avg_feature_events', 'total_session_minutes', 
              'avg_session_minutes', 'corrupted_records_count',
              'active_days_clean', 'total_logins_clean', 'avg_logins_per_day_clean',
              'total_session_minutes_clean']

for col in usage_cols:
    if col in df_master.columns:
        df_master[col] = df_master[col].fillna(0)

df_master['never_logged_in'] = df_master['never_logged_in'].fillna(True)
df_master['low_engagement'] = df_master['low_engagement'].fillna(True)
df_master['potential_outlier'] = df_master['potential_outlier'].fillna(False)

ticket_cols = ['total_tickets', 'dashboard_issue_count', 'product_bug_count', 
               'onboarding_issue_count', 'avg_sentiment', 'avg_first_response_hours',
               'avg_resolution_hours', 'resolution_rate']

for col in ticket_cols:
    if col in df_master.columns:
        df_master[col] = df_master[col].fillna(0)

df_master['primary_complaint_type'] = df_master['primary_complaint_type'].fillna('No_Tickets')
df_master['high_ticket_volume'] = df_master['high_ticket_volume'].fillna(False)

print(f"✓ Filled nulls for customers with no usage/tickets")

# ==============================================================================
# VALIDATION CHECKS
# ==============================================================================

print("\n" + "=" * 80)
print("VALIDATION CHECKS")
print("=" * 80)

# Check for duplicate customer IDs
duplicates = df_master[df_master.duplicated('customer_id', keep=False)]
if len(duplicates) > 0:
    print(f"⚠️  WARNING: {len(duplicates)} duplicate customer_id records found")
else:
    print(f"✓ No duplicate customer_ids")

# Check for customers in usage/tickets but not in customer master
usage_customers = set(df_usage['customer_id'].unique())
ticket_customers = set(df_tickets['customer_id'].unique())
master_customers = set(df_master['customer_id'].unique())

orphan_usage = usage_customers - master_customers
orphan_tickets = ticket_customers - master_customers

if orphan_usage:
    print(f"⚠️  WARNING: {len(orphan_usage)} customers in usage logs not in customer master")
if orphan_tickets:
    print(f"⚠️  WARNING: {len(orphan_tickets)} customers in ticket logs not in customer master")
if not orphan_usage and not orphan_tickets:
    print(f"✓ All usage/ticket records map to valid customer_ids")

# Summary statistics
print("\n" + "=" * 80)
print("FINAL DATASET SUMMARY")
print("=" * 80)
print(f"Total customers: {len(df_master):,}")
print(f"Churned customers: {df_master['is_churned'].sum():,} ({df_master['is_churned'].mean()*100:.1f}%)")
print(f"Date range: {df_master['contract_start_date'].min().date()} to {df_master['contract_end_date'].max().date()}")
print(f"\nKey segments:")
print(f"  - Industry missing: {df_master['industry_missing'].sum():,} ({df_master['industry_missing'].mean()*100:.1f}%)")
print(f"  - Never logged in: {df_master['never_logged_in'].sum():,} ({df_master['never_logged_in'].mean()*100:.1f}%)")
print(f"  - Low engagement: {df_master['low_engagement'].sum():,} ({df_master['low_engagement'].mean()*100:.1f}%)")
print(f"  - High ticket volume: {df_master['high_ticket_volume'].sum():,} ({df_master['high_ticket_volume'].mean()*100:.1f}%)")
print(f"  - Affected by EU corruption: {(df_master['corrupted_records_count'] > 0).sum():,} customers")

print("\n" + "=" * 80)
print("✅ CLEANING COMPLETE - READY FOR ANALYSIS")
print("=" * 80)

# %%
# Save cleaned data for analysis
df_master.to_csv('../data/cleaned_master_data.csv', index=False)
df_usage.to_csv('../data/cleaned_usage_logs.csv', index=False)
df_tickets.to_csv('../data/cleaned_tickets.csv', index=False)
print("\n✓ Saved cleaned datasets to data/ folder")
