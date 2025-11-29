import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

#csv beolvasás
df = pd.read_csv('homerseklet_adatok.csv')

#NaN értékek kezelése
df.ffill(inplace=True)

#date olvashatóvá tétele
df['idopont'] = pd.to_datetime(df['idopont'])
start = df['idopont'].min()

df['idopont_numerikus'] = (df['idopont'] - start).dt.total_seconds() / 3600

#IQR (kiugró érték) kezelése
Q1 = df['homerseklet'].quantile(0.25)
Q3 = df['homerseklet'].quantile(0.75)
IQR = Q3 - Q1

df_clean = df[(df['homerseklet'] > Q1 - 1.5*IQR) &
              (df['homerseklet'] < Q3 + 1.5*IQR)]

#Input/output 
X = df_clean[['idopont_numerikus']]
y = df_clean['homerseklet']

#model tanítása                                                 80%-20%
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, shuffle=False)
#                                                                       50%-50%
X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5, shuffle=False)

#model létrehozásas
models = {  'Lineáris' : LinearRegression(),
            'Döntés_fa' : DecisionTreeRegressor(),
            'RandomForest': RandomForestRegressor(),
            'KNN' : KNeighborsRegressor() }

#adatok hozzáadása a modellekhez
for name, model in models.items():
    model.fit(X_train, y_train)

#predikció, MAE, MSE, R-squared
for name, model in models.items():
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    print(name, "MAE:", mae, "MSE:", mse, "R-squared:", r2)

# Tényleges értékek a teszthalmazon
fig, ax = plt.subplots(figsize=(20,6))

# Tényleges értékek a teszthalmazon
ax.plot(df_clean.loc[y_test.index, 'idopont'], y_test, 
        label='Tényleges', marker='o', color='black')

# Minden modell predikciója
colors = ['red', 'blue', 'green', 'orange']
for color, (name, model) in zip(colors, models.items()):
    pred = model.predict(X_test)
    ax.plot(df_clean.loc[y_test.index, 'idopont'], pred, 
            color=color, linestyle='--', label=name)

ax.set_xlabel('Időpont')
ax.set_ylabel('Hőmérséklet')
ax.set_title('Modellek predikciója a teszthalmazon')
ax.legend()
plt.show()