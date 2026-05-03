print("START")

# getting dataset
from sklearn.datasets import fetch_california_housing
import pandas as pd
data = fetch_california_housing(as_frame=True)
df = data.frame                                       # full DataFrame including target
df.to_csv("california_housing.csv", index=False)
print(df.head())
print(df.describe())



#splitting the dataset
from sklearn.model_selection import train_test_split
dev_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
dev_df.to_csv('california_dev.csv', index=False)
test_df.to_csv('california_test.csv', index=False)
# All our analysis uses ONLY dev_df from here on



# Figure 1 — Histogram of Target Variable (MedHouseVal)
import matplotlib.pyplot as plt
dev_df['MedHouseVal'].hist(bins=50, color='steelblue', edgecolor='white')
plt.xlabel('Median House Value ($100,000s)')
plt.ylabel('Number of Block Groups (frequency)')
plt.title('Distribution of Target Variable')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig1_target_hist.png', dpi=150, bbox_inches='tight')
plt.show()



print("START CAP ANALYSIS")
total number of samples
total = len(dev_df)
# 1. Count how many values are exactly capped at 5.0
cap_count = (dev_df['MedHouseVal'] == 5.0).sum()
# 2. Count how many values are very high (close to cap)
high_count = (dev_df['MedHouseVal'] > 4.5).sum()
# 3. Percentages
cap_percent = (cap_count / total) * 100
high_percent = (high_count / total) * 100
# 4. Print results
print(f"Total samples in dev set: {total}")
print(f"Values exactly at cap (5.0): {cap_count} ({cap_percent:.2f}%)")
print(f"Values > 4.5: {high_count} ({high_percent:.2f}%)")
# 5. Optional: show max/min sanity check
print("\nMin value:", dev_df['MedHouseVal'].min())
print("Max value:", dev_df['MedHouseVal'].max())


fig, axes = plt.subplots(1, 2, figsize=(12, 5))
# # Filter capped values
filtered = dev_df[dev_df['MedHouseVal'] < 5.0]

# (a) MedInc vs Target
hb1 = axes[0].hexbin(filtered['MedInc'], filtered['MedHouseVal'], 
                      gridsize=40, cmap='Blues', mincnt=1)
axes[0].set_xlabel('Median Income (×$10,000)')
axes[0].set_ylabel('Median House Value (×$100k)')
axes[0].set_title('(a) MedInc vs House Value')
plt.colorbar(hb1, ax=axes[0], label='Count')

# (b) AveRooms vs Target
filtered2 = filtered[filtered['AveRooms'] < 12]
hb2 = axes[1].hexbin(filtered2['AveRooms'], filtered2['MedHouseVal'], 
                      gridsize=40, cmap='Reds', mincnt=1)
axes[1].set_xlabel('Average Rooms')
axes[1].set_ylabel('Median House Value (×$100k)')
axes[1].set_title('(b) AveRooms vs House Value')
plt.colorbar(hb2, ax=axes[1], label='Count')
plt.suptitle('Comparative Analysis: Linear vs Nonlinear Trends', fontsize=13)
plt.tight_layout()
plt.savefig('fig_linear_vs_nonlinear.png', dpi=150, bbox_inches='tight')
plt.show()



#Figure 2: Scatter: MedInc vs MedHouseVal
plt.figure(figsize=(9, 6))
dev_df['MedInc'].hist(bins=50, color='steelblue', edgecolor='white')
plt.title('Distribution of Median Income')
plt.xlabel('Median Income (×$10,000)')
plt.ylabel('Number of Block Groups (frequency)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig5_income_hist.png', dpi=150, bbox_inches='tight')
plt.show()


# fig 3:geographic scatter
plt.figure(figsize=(10, 7))
scatter = plt.scatter(dev_df['Longitude'], dev_df['Latitude'],
                      c=dev_df['MedHouseVal'], cmap='viridis',
                      alpha=0.4, s=3)
plt.colorbar(scatter, label='Median House Value (×$100k)')
plt.title('Geographic Distribution of House Values in California')
plt.xlabel('Longitude (degrees)')
plt.ylabel('Latitude (degrees)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig3_geo_scatter.png', dpi=150, bbox_inches='tight')
plt.show()



#Scatter: AveBedrms vs MedHouseVal
plt.figure(figsize=(9, 6))
plt.scatter(dev_df['AveBedrms'], dev_df['MedHouseVal'], 
            alpha=0.1, s=5, color='steelblue')
plt.title('AveBedrms vs Median House Value')
plt.xlabel('Average Bedrooms per House')
plt.ylabel('Median House Value ($100,000s)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig6_bedrms.png', dpi=150, bbox_inches='tight')
plt.show()



#population vs medhouse val
plt.figure(figsize=(9, 6))
plt.scatter(dev_df['Population'], dev_df['MedHouseVal'], 
            alpha=0.1, s=5, color='steelblue')
plt.title('Population vs Median House Value')
plt.xlabel('Population (per Block Group)')
plt.ylabel('Median House Value ($100,000s)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig7_population.png', dpi=150, bbox_inches='tight')
plt.show()


#fig7
plt.figure(figsize=(9, 6))
filtered = dev_df[(dev_df['AveOccup'] < 6) & (dev_df['MedHouseVal'] < 5.0)]
hb = plt.hexbin(filtered['AveOccup'], filtered['MedHouseVal'],
                gridsize=40, cmap='Blues', mincnt=1)
plt.colorbar(hb, label='Count')
plt.title('AveOccup vs Median House Value')
plt.xlabel('Average Occupants per Household')
plt.ylabel('Median House Value ($100,000s)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig7_aveoccup_hexbin.png', dpi=150, bbox_inches='tight')
plt.show()


#fig8
plt.figure(figsize=(9, 6))
filtered = dev_df[dev_df['MedHouseVal'] < 5.0]
hb = plt.hexbin(filtered['HouseAge'], filtered['MedHouseVal'],
                gridsize=40, cmap='Blues', mincnt=1)
plt.colorbar(hb, label='Count')
plt.title('HouseAge vs Median House Value')
plt.xlabel('Median House Age (years)')
plt.ylabel('Median House Value ($100,000s)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig8_houseage_hexbin.png', dpi=150, bbox_inches='tight')
plt.show()


#import seaborn as sns
sample_df = dev_df.sample(500, random_state=42)
sns.pairplot(sample_df, plot_kws={'alpha': 0.3, 's': 10})
plt.suptitle('Pair Plot of All Features', y=1.02, fontsize=13)
plt.savefig('fig_ni3_pairplot.png', dpi=150, bbox_inches='tight')
plt.show()