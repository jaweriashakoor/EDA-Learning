import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# STEP 1: DATA INGESTION (Loading)
# =========================================================
df = pd.read_csv('train.csv')

# =========================================================
# STEP 2: DATA AUDIT (The 4-Point Check)
# =========================================================
print("--- 1. SHAPE CHECK ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n--- 2. STRUCTURAL AUDIT (Info) ---")
print(df.info())

print("\n--- 3. STATISTICAL AUDIT (Describe) ---")
print(df.describe())

print("\n--- 4. NULL COUNT AUDIT ---")
print(df.isnull().sum())

# =========================================================
# STEP 3: DATA CLEANING (The "Sanitization" Phase)
# =========================================================

# A. Removing Duplicates
if df.duplicated().sum() > 0:
    df.drop_duplicates(inplace=True)

# B. Dropping "Garbage" Columns (Too many nulls/Unusable)
df.drop(columns=['Cabin', 'Ticket', 'Name'], inplace=True)

# C. Dropping Missing Rows (Selective Drop)
# We drop rows for 'Embarked' because only 2 are missing (negligible loss)
df.dropna(subset=['Embarked'], inplace=True)

# D. Filling Missing Values (Imputation)
# We fill 'Age' with Median because 177 rows is too many to drop
df['Age'] = df['Age'].fillna(df['Age'].median())

# E. Final Cleanup: Reset Index
df.reset_index(drop=True, inplace=True)

print("\n--- CLEANING VERIFIED ---")
print(df.isnull().sum()) # Should all be 0

# =========================================================
# STEP 4: DATA FILTERING (The 3 Ways to Slice)
# =========================================================

# Way 1: Boolean Indexing (Filtering by condition)
adults_only = df[df['Age'] >= 18]

# Way 2: Column Filtering (Focusing on specific features)
survival_data = df[['Survived', 'Pclass', 'Sex', 'Age']]

# Way 3: Multi-Condition Filtering
rich_survivors = df[(df['Pclass'] == 1) & (df['Survived'] == 1)]

# =========================================================
# STEP 5: VISUALIZATION (The Complete Plot Suite)
# =========================================================

# --- UNIVARIATE PLOTS (One Variable) ---
plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plt.hist(df['Age'], bins=20, color='skyblue', edgecolor='black')
# sns.histplot(df['Age'], bins=20, color='skyblue', kde=False) # SNS EQUIVALENT
plt.title('1. Histogram (Age Distribution)')

plt.subplot(1, 3, 2)
counts = df['Survived'].value_counts()
plt.bar(counts.index.astype(str), counts.values, color=['red', 'green'])
# sns.countplot(x='Survived', data=df, palette=['red', 'green']) # SNS EQUIVALENT
plt.title('2. Bar/Count Plot (Survival Total)')

plt.subplot(1, 3, 3)
plt.boxplot(df['Fare'], vert=False)
# sns.boxplot(x=df['Fare'], color='gold') # SNS EQUIVALENT
plt.title('3. Box Plot (Fare Outliers)')
plt.show()

# --- BIVARIATE & MULTIVARIATE PLOTS (Relationships) ---
plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plt.scatter(df['Age'], df['Fare'], alpha=0.4, c='purple')
# sns.scatterplot(x='Age', y='Fare', data=df, alpha=0.4, color='purple') # SNS EQUIVALENT
plt.title('4. Scatter Plot (Age vs Fare)')

plt.subplot(1, 3, 2)
sns.violinplot(x='Pclass', y='Age', data=df)
plt.title('5. Violin Plot (Age Density per Class)')

plt.subplot(1, 3, 3)
# Sorted trend of Fares
plt.plot(df['Fare'].sort_values().values, color='orange')
# sns.lineplot(data=df['Fare'].sort_values().values, color='orange') # SNS EQUIVALENT
plt.title('6. Line Plot (Fare Trend)')
plt.show()

# --- THE GRAND FINALE: CORRELATION ---
plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('7. Heatmap (Feature Correlations)')
plt.show()

print("\n--- 100% BASIC EDA COMPLETE ---")