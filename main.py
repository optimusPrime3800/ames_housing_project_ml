import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


path = r"C:\Users\Timio\OneDrive\Рабочий стол\practice_ml\idontknow\AmesHousing.csv"
df = pd.read_csv(path)


X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)




numeric_cols = X_train.select_dtypes(include=[np.number]).columns
numeric_imputer = SimpleImputer(strategy='median')  # или 'mean'


categorical_cols = X_train.select_dtypes(include=['object']).columns
categorical_imputer = SimpleImputer(strategy='constant', fill_value='None')


X_train_numeric = pd.DataFrame(
    numeric_imputer.fit_transform(X_train[numeric_cols]),
    columns=numeric_cols,
    index=X_train.index
)

X_train_categorical = pd.DataFrame(
    categorical_imputer.fit_transform(X_train[categorical_cols]),
    columns=categorical_cols,
    index=X_train.index
)

# объединяем обратно
X_train_imputed = pd.concat([X_train_numeric, X_train_categorical], axis=1)

# применяем те же преобразования к тестовой выборке
X_test_numeric = pd.DataFrame(
    numeric_imputer.transform(X_test[numeric_cols]),
    columns=numeric_cols,
    index=X_test.index
)

X_test_categorical = pd.DataFrame(
    categorical_imputer.transform(X_test[categorical_cols]),
    columns=categorical_cols,
    index=X_test.index
)

X_test_imputed = pd.concat([X_test_numeric, X_test_categorical], axis=1)

# ONE-HOT ENCODING 
X_train_encoded = pd.get_dummies(X_train_imputed, drop_first=True)
X_test_encoded = pd.get_dummies(X_test_imputed, drop_first=True)

# выравниваем колонки в train и test (могут различаться после get_dummies)
X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

# 5. УДАЛЕНИЕ ВЫБРОСОВ 
outlier_data = X_train_encoded[["Gr Liv Area"]].copy()
outlier_data["SalePrice"] = y_train.values

iso = IsolationForest(contamination=0.01, random_state=42)
outlier_labels = iso.fit_predict(outlier_data)
mask = outlier_labels == 1

X_train_clean = X_train_encoded.iloc[mask]
y_train_clean = y_train.iloc[mask]

print(f"Удалено выбросов: {(~mask).sum()} из {len(mask)}")



# assert X_train_clean.isna().sum().sum() == 0, "Остались NaN в обучающих данных!"
# assert X_test_encoded.isna().sum().sum() == 0, "Остались NaN в тестовых данных!"

model = Ridge(alpha=10)
model.fit(X_train_clean, y_train_clean)


y_pred = model.predict(X_test_encoded)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"RMSE: {rmse:.2f}")

# ТОП-10 ПРИЗНАКОВ
coefs = pd.Series(model.coef_, index=X_train_clean.columns)
top10 = coefs.abs().sort_values(ascending=False).head(10)
print("\nТоп-10 наиболее важных признаков:")
for feat in top10.index:
    print(f"  {feat}: {coefs[feat]:.2f}")

# ВИЗУАЛИЗАЦИЯ
plt.figure(figsize=(8,5))
plt.scatter(df["Gr Liv Area"], df["SalePrice"], alpha=0.5, s=20)
plt.xlabel("Gr Liv Area")
plt.ylabel("SalePrice")
plt.title("Зависимость цены от жилой площади")
plt.grid(True, alpha=0.3)
plt.show()