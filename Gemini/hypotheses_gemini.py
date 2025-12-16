#%%


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Gemini.data_cleaning_gemini import df_customers, df_usage, df_tickets



#%%
# --- HYPOTHESIS TESTING ---

# Prepare a "Customer Summary" for correlations
# Avg daily usage per customer
user_engagement = df_usage.groupby('customer_id')[['session_minutes', 'logins']].mean().reset_index()
df_master = df_customers.merge(user_engagement, on='customer_id', how='left')

# Add Cohort Month
df_master['cohort_month'] = df_master['contract_start_date'].dt.to_period('M')

# --- HYPOTHESIS A: "Dashboard speed killed engagement" ---
# Test: Check if "slow" tickets correlate with churn or engagement drops
# Identify "slow" tickets
perf_keywords = ['slow', 'lag', 'load', 'dashboard', 'latency']
df_tickets['is_performance_issue'] = df_tickets['ticket_text'].str.contains('|'.join(perf_keywords), case=False, na=False)

# Count performance tickets per customer
perf_counts = df_tickets[df_tickets['is_performance_issue']].groupby('customer_id').size().reset_index(name='perf_ticket_count')
df_master = df_master.merge(perf_counts, on='customer_id', how='left')
df_master['perf_ticket_count'] = df_master['perf_ticket_count'].fillna(0)

# Viz A: Churn Rate vs Engagement (Session Minutes)
plt.figure(figsize=(10, 5))
sns.boxplot(data=df_master, x='is_churned', y='session_minutes')
plt.title('Hypothesis A: Does Low Engagement Drive Churn?')
plt.xlabel('Churned (0=No, 1=Yes)')
plt.ylabel('Avg Daily Session Minutes')
plt.savefig('hyp_a_engagement_churn.png')
plt.close()

# Viz A2: Ticket Volume of "Slow" issues over time
df_tickets['month'] = df_tickets['created_at'].dt.to_period('M')
slow_ticket_trend = df_tickets[df_tickets['is_performance_issue']].groupby('month').size()
plt.figure(figsize=(10, 5))
slow_ticket_trend.plot(kind='line', marker='o')
plt.title('Hypothesis A: Trend of "Slow Dashboard" Tickets')
plt.ylabel('Number of Tickets')
plt.savefig('hyp_a_ticket_trend.png')
plt.close()


# --- HYPOTHESIS B: "Sales acquired wrong customer profile" ---
# Test: Compare Cohort Quality (Onboarding Score)
cohort_quality = df_master.groupby('cohort_month')['initial_onboarding_score'].mean()

# Viz B: Onboarding Score Trend
plt.figure(figsize=(10, 5))
cohort_quality.plot(kind='line', marker='o', color='green')
plt.title('Hypothesis B: Onboarding Score by Cohort')
plt.ylabel('Avg Initial Onboarding Score')
plt.axhline(y=7.0, color='r', linestyle='--', label='Target Score') # Assuming 7 is good
plt.legend()
plt.savefig('hyp_b_onboarding_trend.png')
plt.close()

# --- HYPOTHESIS C: "Natural market saturation" (Bottom of barrel) ---
# Test: Are we discounting more to get customers?
cohort_discount = df_master.groupby('cohort_month')['discount_pct'].mean()
cohort_acv = df_master.groupby('cohort_month')['annual_contract_value'].mean()

# Viz C: Discount Trends
plt.figure(figsize=(10, 5))
cohort_discount.plot(kind='line', marker='o', color='orange')
plt.title('Hypothesis C: Discount % by Cohort')
plt.ylabel('Avg Discount Percentage')
plt.savefig('hyp_c_discount_trend.png')
plt.close()


# --- HYPOTHESIS D: "Support capacity collapse" ---
# Test: Resolution time trends
support_perf = df_tickets.groupby('month')['resolution_hours'].mean()

# Viz D: Resolution Time Trend
plt.figure(figsize=(10, 5))
support_perf.plot(kind='line', marker='o', color='purple')
plt.title('Hypothesis D: Avg Ticket Resolution Time (Hours)')
plt.ylabel('Hours')
plt.savefig('hyp_d_resolution_trend.png')
plt.close()

print("Hypothesis plots generated.")
# %%
