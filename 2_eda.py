import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

#-------Path-------
ROOT = Path(__file__).resolve().parents[1]
DATA_IN = ROOT / "DATA" / "cleaned_india_housing_prices.csv"
EDA_DIR = ROOT / "eda_reports" / "EDA"
EDA_DIR.mkdir(parents=True, exist_ok=True)

#-------Load Data-------
df = pd.read_csv(DATA_IN)
print(f"Loaded cleaned data with shape: {df.shape}")

# Just check
print(df['Parking_Space'].unique())
print(df['Parking_Space'].describe())


#-------Helper-------
def save_plot(fig, name):
  fig.savefig(EDA_DIR/f"{name}.png",dpi=300,bbox_inches="tight")
  plt.close(fig)
  print(f"[Saved]{name}.png")

#1.What is the distribution of property prices?
# Price Distribution
fig = plt.figure(figsize=(8,5))
sns.histplot(df["Price_in_Lakhs"], kde=True)
plt.title("Price Distribution")
plt.figtext(0.5, -0.2, "Insight: Prices are spread evenly across the entire range from 5 lakhs to 50 lakhs, indicating that the dataset contains a balanced mix of low-, mid-, and high-priced properties. There is no sharp peak, suggesting that prices are not concentrated in a specific range but are spread out evenly across the market. The presence of a slight upward curve around the mid-range indicates a moderate concentration of properties between 150–250 lakhs, which may represent the typical urban buyer segment. The smooth KDE line shows a steady pattern without extreme outliers, meaning the dataset does not contain any unusually overpriced properties. Overall, the distribution suggests a diverse housing market covering all budget segments.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "1_Price_Distribution")
print("Insight: Prices are spread evenly accross the entire range.")

#2.	What is the distribution of property sizes?
# Size Distribution
fig = plt.figure(figsize=(8,5))
sns.histplot(df["Size_in_SqFt"], kde=True)
plt.title("Size Distribution")
plt.figtext(0.5, -0.2, "Insight: The distribution of property sizes appears to be fairly uniform across the full range, indicating that the dataset includes a good mix of small, medium, and large-sized homes. There is no sharp concentration in any specific size bracket, which suggests that buyers across all segments (compact to spacious homes) are represented. The KDE curve remains steady without extreme spikes, showing that there are no unusually small or extremely large outlier properties. Overall, the dataset reflects a balanced variety of property sizes, making it suitable for building generalizable models.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "2_Size_Distribution")
print("Insight: The distribution of property sizes appears to be fairly uniform.")

#3.	How does price per sq ft vary by property type?
# Price per SqFt Distribution
fig = plt.figure(figsize=(8,5))
sns.histplot(df["Price_per_SqFt"], kde=True)
plt.title("Price per SqFt")
plt.figtext(0.5, -0.2, "Insight: The Price per SqFt distribution is highly right-skewed, with most properties clustered at the lower end of the range (around 0.02–0.15). This indicates that the majority of homes are priced moderately per square foot, reflecting typical mid-market rates. As the price per SqFt increases, the frequency drops sharply, showing that premium or luxury properties are relatively rare in the dataset. The long right tail highlights a small number of high-end properties with significantly higher price-per-area values. Overall, the distribution suggests a market dominated by affordable-to-midrange housing with limited ultra-luxury segments.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "3_pps_Distribution")
print("Insight: The Price per SqFt distribution is highly right skewed.")

#4.	Is there a relationship between property size and price?
# Relation between Property size and Price
fig = plt.figure(figsize=(8,5))
plt.hexbin(x=df["Size_in_SqFt"], y=df["Price_in_Lakhs"], gridsize=50, cmap='viridis')
plt.colorbar(label="Number of Properties")
plt.title("Relation between Property size and Price")
plt.xlabel("Size_in_SqFt")
plt.ylabel("Price_in_Lakhs")
# Correlation value
corr = df["Size_in_SqFt"].corr(df["Price_in_Lakhs"])
print("Correlation between Price and Property size:", corr)
plt.figtext(0.5, -0.2, "Insight: The scatter plot shows a positive relationship between property size and price, meaning that larger homes generally tend to cost more. However, the relationship is not perfectly linear — there is significant variation in prices even for similar property sizes, suggesting that location, property type, and amenities heavily influence pricing. The dense spread of points indicates a wide diversity of properties, where some small homes are priced highly and some larger homes remain moderately priced. Overall, property size is an important factor in determining price, but it is not the only driver, and price is influenced by multiple interacting features.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "4_Relation_between_Propertysize&Price")
print("Insight: The scatter plot shows a positive relationship between property size and price, meaning that larger homes generally tend to cost more.")

#5.	Are there any outliers in price per sq ft or property size?
# Will check Outliers in pps or Property size using boxplot & IQR method
# A. Outliers Boxplot
fig1 = plt.figure(figsize=(7,4))
sns.boxplot(df["Price_per_SqFt"])
plt.title("Outliers in Price_per_SqFt")
plt.figtext(0.5, -0.3, "Insight: The distribution of Price_per_SqFt shows significant right-skewness, meaning most properties have a low price per sq ft, but a small number of properties have extremely high values.Many outliers are visible above the upper whisker, indicating properties priced much higher than typical market rates.These outliers may represent luxury properties, premium localities, or data entry inconsistencies.The majority of values lie close to the lower range (below ~0.2 lakhs per sq ft), showing that typical housing prices per sq ft remain moderate for most properties.", wrap=True, ha='center', fontsize=10)
save_plot(fig1, "5_A_Outliers in Price_per_SqFt_&_Size_in_SqFt")

fig2 = plt.figure(figsize=(7,4))
sns.boxplot(df["Size_in_SqFt"])
plt.title("Outliers in Size_in_SqFt")
plt.figtext(0.5, -0.3, "Insight: The Size_in_SqFt boxplot shows a fairly balanced distribution with a wide interquartile range, indicating diversity in property sizes across the dataset.While the spread is large (approx. 500–5000 sq ft), there are fewer extreme outliers, suggesting most properties fall within a reasonable size range.A small number of very large properties lie near the upper whisker, representing luxury or villa-type homes.Overall, the size distribution seems natural, without too many unusual or erroneous values.", wrap=True, ha='center', fontsize=10)
save_plot(fig2, "5_B_Outliers in Price_per_SqFt_&_Size_in_SqFt")

# B. Outliers using IQR method
# Outliers in Price_per_SqFt
Q1 = df["Price_per_SqFt"].quantile(0.25)
Q3 = df["Price_per_SqFt"].quantile(0.75)
IQR = Q3-Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers_pps = df[(df["Price_per_SqFt"] < lower) | (df["Price_per_SqFt"] > upper)]
print("Price_per_SqFt Outliers count:", len(outliers_pps))
print("outliers_pps.head()")

# Outliers in Size_in_SqFt
Q1 = df["Size_in_SqFt"].quantile(0.25)
Q3 = df["Size_in_SqFt"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers_size = df[(df["Size_in_SqFt"] < lower) | (df["Size_in_SqFt"] > upper)]
print("Size_in_SqFt Outliers count:", len(outliers_size))
print("Outliers_size.head()")

# 6.	What is the average price per sq ft by state?
# Calculate average price per sqft by state
avg_pps_state = df.groupby("State")["Price_per_SqFt"].mean().sort_values(ascending=False)
print("Average Price Per State:", avg_pps_state)

# Plotting
fig = plt.figure(figsize=(10,6))
sns.barplot(x=avg_pps_state.index, y=avg_pps_state.values, palette='viridis')
plt.xticks(rotation=45)
plt.title("Average Price_per_sqft by State")
plt.figtext(0.5, -0.3, "Insight: The bar chart shows the average cost per sqft across different states in India.The values look very close to each other, meaning there is not a big difference in price per sqft from one state to another.Karnataka, Andhra Pradesh, and Uttar Pradesh appear on the left, showing slightly higher price per sqft.Punjab, Rajasthan, and Delhi appear on the right, showing slightly lower average price per sqft.Overall, differences between states are very small, indicating a uniform pricing trend in the dataset.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "6_Average_Price_per_sqft_by_State")
print("Insight: The bar chart shows the average cost per sqft across different states in India.")

#7.	What is the average property price by city?
# Calculate Average property price by city
avg_pp_city = df.groupby("City")["Price_in_Lakhs"].mean().sort_values(ascending=False)
print("Average Property Price:", avg_pp_city)

#Plotting
fig = plt.figure(figsize=(10,7))
sns.barplot(x=avg_pp_city.index, y=avg_pp_city.values, palette='viridis')
plt.xticks(rotation=45)
plt.title("Average Property Price by City")
plt.figtext(0.5, -0.2, "Insight: City does not appear to influence property prices in this dataset.Investors may need to rely on micro-level attributes (locality, amenities, size) instead of city-level pricing.Real estate returns may be similar across regions based on this data.This uniform pricing suggests equal investment potential across all cities. Locality-level trends should be analyzed for sharper insights.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "7_Average_property_price_by_City")
print("Insight: The chart shows the average total property price in different cities.")

#8.	What is the median age of properties by locality?
# Median Age of Properties by Locality
# 8. Median Age of Properties by Locality
fig = plt.figure(figsize=(14, 6))
median_age_locality = df.groupby("Locality")["Age_of_Property"].median().sort_values()

sns.barplot(x=median_age_locality.index[:20],  # show top 20 to avoid clutter
            y=median_age_locality.values[:20],
            palette="viridis")

plt.xticks(rotation=75)
plt.title("Median Age of Properties by Locality (Top 20)")
plt.xlabel("Locality")
plt.ylabel("Median Age (Years)")
plt.tight_layout()
plt.figtext(0.5, -0.2, "Insight: The median property age across the top 20 localities is very similar, ranging roughly between 16–18 years.There is no major variation; most localities consist of properties built around the same time period.Localities like Locality_439 and Locality_466 have the oldest median property age in this group.Overall, property age does not differ drastically among the top localities, suggesting balanced development across regions.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "8_Median_age_property")

#9.	How is BHK distributed across cities?
# BHK Distribution Across Cities
fig = plt.figure(figsize=(16, 6))
sns.countplot(data=df, x="City", hue="BHK", palette="viridis")

plt.title("BHK Distribution Across Cities")
plt.xlabel("City")
plt.ylabel("Count of Properties")
plt.xticks(rotation=75)
plt.tight_layout()
plt.figtext(0.5, -0.2, "Insight: Every city shows a balanced distribution across 1 BHK to 5 BHK units.The height difference between bars is small, meaning each BHK category appears in nearly equal numbers across cities.No city heavily dominates in a specific BHK type, indicating consistent demand for all BHK sizes.Cities like Pune, Bangalore, Hyderabad, Mumbai, etc., show uniform patterns, suggesting a healthy mix of small and large homes.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "9_BHK_distribution_across_cities")
print("\nInsight:")
print("The plot shows how different BHK configurations (1BHK, 2BHK, 3BHK, etc.) are distributed across various cities."
      "Cities with higher bars for 2BHK or 3BHK indicate greater demand or availability of mid-sized homes. "
      "Some cities may show higher counts for larger BHK units, indicating premium residential areas.")

# 10. Price trends for the Top 5 Most Expensive Localities

# Step 1: Compute average price by locality
locality_price = df.groupby("Locality")["Price_in_Lakhs"].mean().sort_values(ascending=False)

# Step 2: Select top 5 most expensive localities
top5_localities = locality_price.head(5)
print("\nTop 5 Most Expensive Localities:\n", top5_localities)

# Step 3: Create a line-style plot for comparison
fig = plt.figure(figsize=(10, 5))
sns.lineplot(x=top5_localities.index, y=top5_localities.values, marker="o", linewidth=3)

plt.title("Price Trends of Top 5 Most Expensive Localities")
plt.xlabel("Locality")
plt.ylabel("Average Price (Lakhs)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.figtext(0.5, -0.2, "Insight: Among the top 5 expensive localities, Locality_395 has the highest average property price (above 275 lakhs).There is a slight downward trend as the ranking goes down: prices drop gradually from Locality_395 to Locality_203.The decline is not sharp, meaning all 5 localities remain premium areas with very similar price ranges.Despite minor variations, the top 5 locations maintain a consistently high pricing level, reinforcing their luxury status.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "10_Top_5_expensive_localities")
print("\nInsight:")
print("The plot compares the average property prices of the top 5 most expensive localities. "
      "Even without time-series data, the trend-style graph shows which localities consistently "
      "command premium property prices. The steep upward/downward differences indicate how sharply "
      "these localities differ in price compared to each other.")

#11.	How are numeric features correlated with each other?
# Select numeric columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])

# Compute correlation matrix
corr_matrix = numeric_df.corr()

# Display correlation matrix
print("\n Correlation matrix:\n", corr_matrix)

# Plot Heatmap
fig = plt.figure(figsize=(12,8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap of Numeric features")
plt.figtext(0.5, -0.2, "Insight: Most numeric features show very weak or no correlation with each other — the values are close to 0, meaning they don’t strongly influence each other.Price (in Lakhs) is moderately positively correlated with:Good_Investment_score (~0.55)Future_Price_5Yr (~0.55) This means higher-priced properties are often predicted to be better long-term investments.Price_per_sqft and Size_in_sqft show almost no correlation, meaning large properties are not always expensive per sq ft.Nearby schools/hospitals have almost zero correlation with price or investment score.Overall: No strong linear relationships except investment-related variables.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "11_Correlation_of_Numeric_Features")

#12.	How do nearby schools relate to price per sq ft?
fig = plt.figure(figsize=(8,5))
sns.scatterplot(
    data=df,
    x='Nearby_Schools',
    y='Price_per_SqFt',
    alpha=0.4
)
sns.regplot(
    data=df,
    x='Nearby_Schools',
    y='Price_per_SqFt',
    scatter=False,
    color='red'
)
plt.title("Relation between nearby schools and price per sqft")
plt.xlabel("Number_of_Nearby_Schools")
plt.ylabel("Price_per_SqFt")
plt.figtext(0.5, -0.2, "Insight: The points are spread vertically in columns, meaning for each number of schools (1–10), price per sq ft varies heavily.There is no clear upward or downward trend.The red line is almost flat, confirming no relationship.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "12_Relation_between_nearby_schools_&_price_per_sqft")

# 13.	How do nearby hospitals relate to price per sq ft?
fig = plt.figure(figsize=(8,5))
sns.scatterplot(
  data=df,
  x='Nearby_Hospitals',
  y='Price_per_SqFt',
  alpha=0.4
)

sns.regplot(
  data=df,
  x='Nearby_Hospitals',
  y='Price_per_SqFt',
  scatter=False,
  color='red'
)

plt.title("Relation between nearby hospitals and price per sqft")
plt.xlabel('Number of Hospitaals')
plt.ylabel('Price per SqFt')
plt.figtext(0.5, -0.2, "Insight: Similar vertical patterns appear for each number of hospitals.Price per sq ft does not increase or decrease consistently when more hospitals are nearby.The trend line is flat → showing no correlation.", wrap=True, ha='center', fontsize=10)
save_plot(fig, "13_Relation_between_nearby_hospitals_and_price_per_sqft")

#14.	How does price vary by furnished status?
fig = plt.figure(figsize=(10,8))
sns.barplot(
  data = df,
  x = 'Furnished_Status',
  y = 'Price_in_Lakhs',
  estimator = np.mean,
  ci = None,
  palette='viridis'
)
plt.title("Price_bu_Furnished_Status")
plt.xlabel ('Furnished_Status')
plt.ylabel ('Price_in_Lakhs')
plt.xticks(rotation = 0)
plt.figtext(0.5, -0.2,"Insight: Furnished, unfurnished, and semi-furnished properties all have very similar average prices (around 255 Lakhs).Differences are too small to be meaningful.", wrap=True, ha='center', fontsize=10)
plt.tight_layout()
save_plot(fig, "14_Price_by_Furnished_Status")

#15.	How does price per sq ft vary by property facing direction?
fig = plt.figure(figsize=(10,8))
sns.barplot(
  data = df,
  x='Facing',
  y='Price_per_SqFt',
  estimator = np.mean,
  ci = None,
  palette = 'viridis'
)
plt.title("Price_per_SqFt_by_Facing")
plt.xlabel ('Facing')
plt.ylabel ('Price_per_SqFt')
plt.xticks(rotation = 0)
plt.figtext(0.5, -0.2, "Insight: The price per sq ft for West, North, South, and East facing homes are almost identical.Very small differences (0.13–0.135) → not meaningful.", wrap=True, ha='center', fontsize=10)
plt.tight_layout()
save_plot(fig, "15_Price_per_SqFt_by_Facing")

#16.	How many properties belong to each owner type?
fig = plt.figure(figsize=(12,10))
sns.countplot(data =df, x ='Owner_Type', palette ='viridis')
plt.title("Number of Properties by Owner Type")
plt.xlabel("Owner Type")
plt.ylabel("Count")
plt.xticks(rotation = 45)
plt.figtext(0.5, -0.2, "Insight: All three owner categories — Owner, Builder, and Agent — have almost the same number of listings.This means the dataset represents a diverse mix of property sellers, without major bias toward any particular owner type.Balanced distribution ensures that property prices and characteristics are not overly influenced by any single seller group.Real estate activities appear well-spread among individuals, builders, and intermediaries.", wrap=True, ha='center', fontsize=10)
plt.tight_layout()
save_plot(fig, "16_Number_of_Properties_by_Owner_Type")

#17.	How many properties are available under each availability status?
fig = plt.figure(figsize=(12,10))
sns.countplot(data =df, x ='Availability_Status', palette ='viridis')
plt.title("Number of Properties by Availability Status")
plt.xlabel("Availability_Status")
plt.ylabel("Count")
plt.xticks(rotation = 45)
plt.figtext(0.5, -0.2, "Insight: The dataset shows almost equal numbers of properties that are “Ready to Move” and “Under Construction.”This indicates a balanced real estate market, with strong representation for both buyers who prefer immediate possession and those investing in upcoming projects.Neither segment dominates the market, suggesting steady construction activity and healthy availability across different project stages.", wrap=True, ha='center',va='center', transform=plt.gca().transAxes, fontsize=10)
plt.tight_layout()
save_plot(fig, "17_Number_of_Properties_by_Availability_Status")

#18.	Does parking space affect property price?
fig = plt.figure(figsize=(10,8))
sns.scatterplot(data=df, x='Parking_Space', y='Price_in_Lakhs', alpha=0.5)
plt.title("Parking Space affect Property Price")
plt.xlabel("Number of Parking Space")
plt.ylabel("Price_in_Lakhs")
plt.figtext(0.5, -0.2, "Insight: The dataset contains no valid values for Parking_Space (all entries are NaN). Therefore, it is not possible to analyze whether parking availability affects property price. Additional data would be required to explore this relationship.", wrap=True, ha='center', va='center', transform=plt.gca().transAxes, fontsize=10)
plt.tight_layout()
save_plot(fig, "18_Parking space by property price")

#19.	How do amenities affect price per sq ft?
fig = plt.figure(figsize=(10,8))
sns.scatterplot(data=df, x='Amenities', y='Price_per_SqFt', alpha=0.5)
plt.title("Amenities by Price_per_sqft")
plt.xlabel('Amenities')
plt.ylabel('Price_per_SqFt')
plt.figtext(0.5, -0.2, "Insight:", wrap=True, ha='center', va='center', transform=plt.gca().transAxes, fontsize=10)
save_plot(fig, "19_Amenities_by_Price_per_SqFt")

#20.A. How does public transport accessibility relate to price per sq ft or investment potential?
fig = plt.figure(figsize=(10,8))
sns.scatterplot(data=df, x='Public_Transport_Accessibility', y='Price_per_SqFt', alpha=0.5)
plt.title("Public Transport by Price per sqft")
plt.xlabel("Public transport accessibility score")
plt.ylabel("Price per sqft")
plt.figtext(0.5, -0.2, "Insight:", wrap=True, ha='center', va='center', transform=plt.gca().transAxes, fontsize=10)
save_plot(fig, "20_A_Transport_accessibility_relate_to_price_per_sqft")

#20.B. How does public transport accessibility relate to price per sq ft or investment potential?
fig = plt.figure(figsize=(10,8))
sns.scatterplot(data=df, x='Good_Investment', y='Public_Transport_Accessibility', alpha=0.5)
plt.title("Good Investment by Public Transport")
plt.xlabel("Good_Investment")
plt.ylabel("Public_Transport")
plt.figtext(0.5, -0.2, "Insight:", wrap=True, ha='center', va='center', transform=plt.gca().transAxes, fontsize=10)
save_plot(fig, "20_B_Transport_accessibility_relate_to_good_investment")

