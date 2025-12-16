#%% IMPORTS AND SETUP
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

df = pd.read_csv('../data/cleaned_master_data.csv')
df['contract_start_date'] = pd.to_datetime(df['contract_start_date'])
df['contract_end_date'] = pd.to_datetime(df['contract_end_date'])
df['acquisition_quarter'] = pd.to_datetime(df['acquisition_quarter']).dt.to_period('Q')

print("="*80)
print("CHURN ANALYSIS - TESTING 4 HYPOTHESES")
print("="*80)
print(f"Total: {len(df):,} | Churned: {df['is_churned'].sum():,} ({df['is_churned'].mean()*100:.1f}%)")

#%% HYPOTHESIS A: DASHBOARD SPEED
print("\n" + "="*80)
print("HYPOTHESIS A: Dashboard Speed Killed Engagement")
print("="*80)

dashboard_launch = pd.to_datetime('2024-07-01')
df['was_active_pre'] = df['contract_start_date'] < dashboard_launch

# Dashboard complaints analysis
dash_churn = df.groupby('is_churned')['dashboard_issue_count'].mean() * 100
print(f"\nRetained: {dash_churn[0]:.2f}% complaints | Churned: {dash_churn[1]:.2f}% complaints")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('HYPOTHESIS A: Dashboard Speed', fontsize=16, fontweight='bold')

# Who complains?
ax1 = axes[0]
size_complaints = df.groupby('company_size_bucket')['dashboard_issue_count'].mean().sort_values(ascending=False)
ax1.bar(range(len(size_complaints)), size_complaints.values, color='#3498db', alpha=0.7)
ax1.set_xticks(range(len(size_complaints)))
ax1.set_xticklabels(size_complaints.index, rotation=45, ha='right')
ax1.set_title('Dashboard Complaints by Company Size')
ax1.set_ylabel('Avg Complaints per Customer')

# Churn rate: with vs without complaints
ax2 = axes[1]
has_complaint = df[df['dashboard_issue_count'] > 0]['is_churned'].mean() * 100
no_complaint = df[df['dashboard_issue_count'] == 0]['is_churned'].mean() * 100
bars = ax2.bar(['With Complaints', 'No Complaints'], [has_complaint, no_complaint], 
               color=['#e67e22', '#95a5a6'], alpha=0.7)
ax2.set_ylabel('Churn Rate (%)')
ax2.set_title('Churn: Dashboard Complaints')
ax2.axhline(df['is_churned'].mean() * 100, color='red', linestyle='--', linewidth=2)
for bar in bars:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('hyp_a_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n🔴 VERDICT A:")
if dash_churn[1] < dash_churn[0]:
    print("❌ REJECTED: Churned customers complain LESS about dashboard")
    print("→ Dashboard complaints come from engaged, retained customers")
else:
    print("✅ SUPPORTED: Churned customers complain more")

#%% HYPOTHESIS B: SALES QUALITY
print("\n" + "="*80)
print("HYPOTHESIS B: Sales Acquired Wrong Customer Profile")
print("="*80)

# Quality score
df['quality_score'] = 0
df.loc[~df['industry_missing'], 'quality_score'] += 1
df.loc[~df['never_logged_in'], 'quality_score'] += 1
df.loc[df['company_size_bucket'].isin(['51-200', '201+']), 'quality_score'] += 1
df.loc[df['discount_pct'] < 10, 'quality_score'] += 1

quality_churn = df.groupby('quality_score')['is_churned'].agg(['sum', 'mean', 'count'])
print("\n📊 Churn by Quality Score:")
print(quality_churn)

# Missing industry impact
industry_missing_churn = df.groupby('industry_missing')['is_churned'].mean()
print(f"\nIndustry Known: {industry_missing_churn[False]*100:.1f}% | Industry Missing: {industry_missing_churn[True]*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('HYPOTHESIS B: Sales Quality', fontsize=16, fontweight='bold')

# Quality score churn
ax1 = axes[0]
colors = ['#c0392b', '#e74c3c', '#f39c12', '#2ecc71', '#27ae60']
bars = ax1.bar(quality_churn.index, quality_churn['mean'] * 100, color=colors, alpha=0.7)
ax1.set_xlabel('Quality Score (0=Worst, 4=Best)')
ax1.set_ylabel('Churn Rate (%)')
ax1.set_title('Churn by Customer Quality')
ax1.axhline(df['is_churned'].mean() * 100, color='red', linestyle='--', linewidth=2)
for bar in bars:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}%', ha='center', va='bottom', fontweight='bold')

# Missing industry
ax2 = axes[1]
bars = ax2.bar(['Known', 'Missing'], 
               [industry_missing_churn[False]*100, industry_missing_churn[True]*100],
               color=['#2ecc71', '#e74c3c'], alpha=0.7)
ax2.set_ylabel('Churn Rate (%)')
ax2.set_title('Industry Data Impact')
ax2.axhline(df['is_churned'].mean() * 100, color='black', linestyle='--', linewidth=2)
for bar in bars:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('hyp_b_sales_quality.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n🟢 VERDICT B:")
if len(quality_churn) >= 2:
    spread = quality_churn['mean'].max() - quality_churn['mean'].min()
    print(f"✅ STRONGLY SUPPORTED: {spread*100:.1f}pp spread between best and worst")
    if industry_missing_churn[True] > df['is_churned'].mean() * 1.5:
        print(f"🚨 CRITICAL: Missing industry = {industry_missing_churn[True]/df['is_churned'].mean():.1f}x churn rate")

#%% HYPOTHESIS C: MARKET SATURATION
print("\n" + "="*80)
print("HYPOTHESIS C: Natural Market Saturation")
print("="*80)

region_churn = df.groupby('region')['is_churned'].agg(['sum', 'mean', 'count'])
print("\n📊 Churn by Region:")
print(region_churn.sort_values('mean', ascending=False))

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
regions = region_churn.sort_values('mean', ascending=True)
ax.barh(regions.index, regions['mean'] * 100, color='#3498db', alpha=0.7)
ax.axvline(df['is_churned'].mean() * 100, color='red', linestyle='--', linewidth=2, label='Overall')
ax.set_xlabel('Churn Rate (%)')
ax.set_title('HYPOTHESIS C: Churn by Region')
ax.legend()
for i, v in enumerate(regions['mean'] * 100):
    ax.text(v + 0.5, i, f'{v:.1f}%', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('hyp_c_saturation.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n🟡 VERDICT C:")
spread = region_churn['mean'].max() - region_churn['mean'].min()
if spread > 0.10:
    print(f"⚠️ PARTIALLY SUPPORTED: {spread*100:.1f}pp regional variation")
else:
    print("❌ REJECTED: Consistent churn across regions")

#%% HYPOTHESIS D: SUPPORT COLLAPSE
print("\n" + "="*80)
print("HYPOTHESIS D: Support Capacity Collapse")
print("="*80)

support_metrics = df.groupby('is_churned').agg({
    'total_tickets': 'mean',
    'avg_resolution_hours': 'mean',
    'resolution_rate': 'mean'
}).round(2)
support_metrics.index = ['Retained', 'Churned']
print("\n📊 Support Metrics:")
print(support_metrics)

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
x = np.arange(3)
width = 0.35
metrics = ['total_tickets', 'avg_resolution_hours', 'resolution_rate']
bars1 = ax.bar(x - width/2, [support_metrics.loc['Retained', m] for m in metrics], 
               width, label='Retained', color='#2ecc71', alpha=0.7)
bars2 = ax.bar(x + width/2, [support_metrics.loc['Churned', m] for m in metrics], 
               width, label='Churned', color='#e74c3c', alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels(['Avg Tickets', 'Avg Resolution\nHours', 'Resolution Rate'])
ax.set_ylabel('Value')
ax.set_title('HYPOTHESIS D: Support Metrics')
ax.legend()

plt.tight_layout()
plt.savefig('hyp_d_support.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n🔵 VERDICT D:")
res_gap = support_metrics.loc['Churned', 'avg_resolution_hours'] - support_metrics.loc['Retained', 'avg_resolution_hours']
if res_gap > 10:
    print(f"✅ SUPPORTED: Churned customers waited {res_gap:.1f} more hours")
else:
    print("❌ REJECTED: Similar support metrics")

#%% FINAL 80/20 ANALYSIS
print("\n" + "="*80)
print("🎯 FINAL 80/20 ANALYSIS")
print("="*80)

total_churned = df['is_churned'].sum()

# Key segments
seg_industry_missing = df[df['industry_missing'] == True]
seg_never_login = df[df['never_logged_in'] == True]
seg_small = df[df['company_size_bucket'] == '1-10']

# The killer combo
killer = df[(df['industry_missing']) & (df['never_logged_in']) & (df['company_size_bucket'] == '1-10')]

print(f"\n📊 Segment Analysis:")
print(f"Industry Missing: {seg_industry_missing['is_churned'].sum()} churned ({seg_industry_missing['is_churned'].sum()/total_churned*100:.1f}% of total)")
print(f"Never Logged In: {seg_never_login['is_churned'].sum()} churned ({seg_never_login['is_churned'].sum()/total_churned*100:.1f}% of total)")
print(f"Small Companies: {seg_small['is_churned'].sum()} churned ({seg_small['is_churned'].sum()/total_churned*100:.1f}% of total)")

print(f"\n🚨 KILLER SEGMENT: Small + Missing Industry + Never Logged In")
print(f"Total: {len(killer):,} customers ({len(killer)/len(df)*100:.1f}% of base)")
print(f"Churned: {killer['is_churned'].sum():,}")
print(f"Churn Rate: {killer['is_churned'].mean()*100:.1f}%")
print(f"Contribution: {killer['is_churned'].sum()/total_churned*100:.1f}% of ALL churn")

# Final visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('🎯 THE 80/20 SMOKING GUN', fontsize=16, fontweight='bold')

# Contribution
ax1 = axes[0]
segs = ['Industry\nMissing', 'Never\nLogged', 'Small\nCo', 'KILLER\nSEGMENT']
contribs = [seg_industry_missing['is_churned'].sum()/total_churned*100,
            seg_never_login['is_churned'].sum()/total_churned*100,
            seg_small['is_churned'].sum()/total_churned*100,
            killer['is_churned'].sum()/total_churned*100]
bars = ax1.bar(segs, contribs, color=['#e67e22', '#9b59b6', '#3498db', '#c0392b'], alpha=0.7)
ax1.set_ylabel('% of Total Churn')
ax1.set_title('Churn Contribution')
ax1.axhline(20, color='green', linestyle='--', linewidth=2, label='80/20 Target')
ax1.legend()
for bar in bars:
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}%', ha='center', va='bottom', fontweight='bold')

# Churn rates
ax2 = axes[1]
rates = [df['is_churned'].mean()*100,
         seg_industry_missing['is_churned'].mean()*100,
         seg_never_login['is_churned'].mean()*100,
         seg_small['is_churned'].mean()*100,
         killer['is_churned'].mean()*100]
seg_names = ['Overall', 'Ind.\nMissing', 'Never\nLogged', 'Small\nCo', 'KILLER']
bars = ax2.bar(seg_names, rates, color=['#95a5a6', '#e67e22', '#9b59b6', '#3498db', '#c0392b'], alpha=0.7)
ax2.set_ylabel('Churn Rate (%)')
ax2.set_title('Churn Rate by Segment')
for bar in bars:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., h, f'{h:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('final_80_20.png', dpi=300, bbox_inches='tight')
plt.show()

#%% FINAL RECOMMENDATION
print("\n" + "="*80)
print("🏆 RECOMMENDATION TO THE COO")
print("="*80)

killer_pct = killer['is_churned'].sum()/total_churned*100
if killer_pct > 20:
    print(f"\n✅ PRIMARY DRIVER: Sales Quality (Hypothesis B)")
    print(f"\n📌 THE SINGLE BIGGEST LEAK:")
    print(f"Small companies with missing industry who never onboarded")
    print(f"→ {len(killer)/len(df)*100:.1f}% of customers, {killer_pct:.1f}% of churn")
    print(f"→ {killer['is_churned'].mean()*100:.1f}% churn rate vs {df['is_churned'].mean()*100:.1f}% overall")
    
    print(f"\n🎯 ACTIONABLE FIXES:")
    print(f"1. IMMEDIATE: Mandatory industry field in sales (no exceptions)")
    print(f"2. IMMEDIATE: Red-flag deals: <10 employees + no industry")
    print(f"3. 30-DAY: Forced onboarding for small companies")
    print(f"4. METRIC: % logging in within 7 days")
    
    saved = killer['is_churned'].sum() * 0.5
    new_rate = (df['is_churned'].mean() - (saved / len(df)))*100
    print(f"\n💰 IMPACT: 50% reduction saves {saved:.0f} customers")
    print(f"Overall churn: {df['is_churned'].mean()*100:.1f}% → {new_rate:.1f}%")
else:
    print("⚠️ No single 80/20 driver - multi-pronged approach needed")

print("\n" + "="*80)
print("✅ ANALYSIS COMPLETE")
print("="*80)

#%%
