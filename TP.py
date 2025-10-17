import pandas as pd
import matplotlib.pyplot as plt
# Traitement et visualisation de donnees

# 1. Exploration et compréhension
## 1. Analyse exploratoire des données (Exploratory Data Analysis-EDA)
usefull_columns=['Date','Open','High','Low', 'Close','Volume']
df_cac=pd.read_csv("./TP/cac40.csv",sep=',', usecols=usefull_columns)
print(df_cac.head())
print(df_cac.info())

df_cac["Open"]=df_cac["Open"].astype("float32")
df_cac["Close"]=df_cac["Close"].astype("float32")
df_cac["Volume"]=df_cac["Volume"].astype("float32")
df_cac["High"]=pd.to_numeric(df_cac["High"], errors="coerce").astype("float32")
df_cac["Low"]=pd.to_numeric(df_cac["Low"], errors="coerce").astype("float32")
df_cac["Date"] = pd.to_datetime(df_cac["Date"])

print(df_cac.info())

## 2. Nettoyage et mise en forme
print(df_cac.info())
df_cac.set_index("Date", inplace=True)
df_cac.sort_values("Date", inplace=True)

###nombre de jour manquants
all_dates = pd.date_range(start=df_cac.index.min(), end=df_cac.index.max(), freq='D')
missing_dates = all_dates.difference(df_cac.index)
print("Jours manquants :",len(missing_dates) )

## suppression double/manquant
clean_df=df_cac.dropna()
clean_df=clean_df.dropna(axis=1,how="all")
clean_df=clean_df.drop_duplicates()

missing_values = pd.concat([df_cac, clean_df]).drop_duplicates(keep=False)
missing_values.to_csv('./TP/missing_duplicates_values.csv')

df_cac=clean_df
print(df_cac.info())

## 3. Analyse visuelle de base via graphiques (Matplotlib)

###graphique du close sur toute la période
plt.figure(figsize=(10,6))
plt.plot(df_cac.index, df_cac["Close"], color="red", label="Prix", marker="o")
plt.title(f"Évolution du CAC40 Close sur une période")
plt.xlabel("Date")
plt.ylabel("Prix")
plt.grid(True)
plt.show()

### graphique avec les prix, le volume et la volatilité
df_cac["Volatility"]=df_cac["High"]-df_cac["Low"]
correlation=df_cac[["Volume","Close","Volatility"]].corr()

plt.figure(figsize=(6,5))
plt.imshow(correlation, cmap="coolwarm", interpolation="nearest")
plt.colorbar(label="Corrélation")
plt.xticks(range(len(correlation.columns)), correlation.columns)
plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Graphique de corrélation (Volume, Close, Volatilité)")
plt.tight_layout()
plt.show()
print(correlation)


### historigramme du rendement 

df_cac["Return"] = df_cac["Close"].pct_change()

plt.figure(figsize=(10,6))
plt.hist(df_cac["Return"].dropna(), bins=50, color='purple', alpha=0.7)
plt.title("Distribution des rendements journaliers du CAC40")
plt.xlabel("Rendement")
plt.ylabel("Fréquence")
plt.grid(True)
plt.show()

# 2. Détection d’anomalies
# 3. Phase d’analyse statistique
# 4. Prédiction avec du Machine Learning