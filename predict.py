import pandas as pd
import numpy as np
import os
import glob 
import seaborn as sns
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
os.chdir('C:/Users/tange/OneDrive/Documents/machine & deeplearning/projects/project1/city files')
csv_files = glob.glob("*.csv")
if not csv_files:
    raise FileNotFoundError("No CSV files found in the directory.")
df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
df.to_csv("merged_house_prices.csv", index=False)
print("Merged CSV saved as 'merged_house_prices.csv'")
label_encoder = LabelEncoder()
df['Location'] = label_encoder.fit_transform(df['Location'])
X = df[['Area', 'Location']]
y = df['Price']
scaler = StandardScaler()
X[['Area']] = scaler.fit_transform(X[['Area']])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = xgb.XGBRegressor(
    objective="reg:squarederror", 
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=5,
    tree_method="hist" 
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.2f}")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R-Squared Score: {r2_score(y_test, y_pred):.2f}")
sns.histplot(df["Price"], bins=30, kde=True)
plt.title("House Price Distribution")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs. Predicted House Prices (XGBoost)")
plt.show()
area = float(input("Enter the house area (in sqft): "))
location = input("Enter the location: ")
if location in label_encoder.classes_:
    location_encoded = label_encoder.transform([location])[0]
else:
    print("Location not found in training data! Using default encoding.")
    location_encoded = -1  
area_scaled = scaler.transform([[area]])[0][0]
new_house = np.array([[area_scaled, location_encoded]])
predicted_price = model.predict(new_house)
print(f"Predicted House Price: ${predicted_price[0]:,.2f}")