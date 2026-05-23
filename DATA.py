import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import re
print("a) Libraries Imported")

with open('a_batch.txt', 'r') as file:
    file_content = file.read()

found_numbers = re.findall(r'(\d+\.?\d*)\s+(\d+\.?\d*)', file_content)

my_data = pd.DataFrame(found_numbers, columns=['Media', 'Sales'])

my_data = my_data.astype(float)

print("b) Data Imported Successfully")
print(my_data.head())

print("\nc) Data Analysis")
print(my_data.describe())

media_data = my_data['Media'].values
sales_data = my_data['Sales'].values

print("\nd) feature variable and target variable declared")

plt.scatter(media_data, sales_data, color='orange', label='Real Data')
plt.title('Relationship between Media and Sales')
plt.xlabel('Media')
plt.ylabel('Sales')
plt.legend()
plt.show()

media_reshaped = media_data.reshape(-1, 1)
sales_reshaped = sales_data.reshape(-1, 1)

print(f"\nf) Reshaped Media Size: {media_reshaped.shape}")

my_model = LinearRegression()
my_model.fit(media_reshaped, sales_reshaped)

print("\ng) Model Results")
print(f"Slope (Coefficient): {my_model.coef_[0][0]:.2f}")
print(f"Intercept: {my_model.intercept_[0]:.2f}")

plt.scatter(media_data, sales_data, color='orange', label='Real Data')

predicted_sales = my_model.predict(media_reshaped)
plt.plot(media_data, predicted_sales, color='blue', linewidth=3, label='Prediction Line')

plt.title('Final Linear Regression Graph')
plt.xlabel('Media')
plt.ylabel('Sales')
plt.legend()
plt.show()