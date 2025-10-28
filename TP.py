import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
# Traitement et visualisation de donnees

# 1. Exploration et compréhension
## 1. Analyse exploratoire des données (Exploratory Data Analysis-EDA)
usefull_columns=['Date','Open','High','Low', 'Close','Volume']
df_cac=pd.read_csv("./cac40.csv",sep=',', usecols=usefull_columns)

mem_before=df_cac.memory_usage(deep=True).sum()


print(df_cac.head())
print(df_cac.info())

df_cac["Open"]=df_cac["Open"].astype("float32")
df_cac["Close"]=df_cac["Close"].astype("float32")
df_cac["Volume"]=df_cac["Volume"].astype("float32")
df_cac["High"]=pd.to_numeric(df_cac["High"], errors="coerce").astype("float32")
df_cac["Low"]=pd.to_numeric(df_cac["Low"], errors="coerce").astype("float32")
df_cac["Date"] = pd.to_datetime(df_cac["Date"])



## 2. Nettoyage et mise en forme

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
missing_values.to_csv('./missing_duplicates_values.csv')

df_cac=clean_df

## suppression des valeurs négatives
df_cac = df_cac[(df_cac["Open"] > 0) ]
df_cac = df_cac[(df_cac["Close"] > 0) ]
df_cac = df_cac[(df_cac["High"] > 0) ]
df_cac = df_cac[(df_cac["Low"] > 0) ]
df_cac = df_cac[(df_cac["Volume"] > 0) ]


             
print(df_cac.head())
print(df_cac.info())   
print("Mémoire avant nettoyage",mem_before)
print("Mémoire après nettoyage",df_cac.memory_usage(deep=True).sum())

## 3. Analyse visuelle de base via graphiques (Matplotlib)

###graphique du close sur toute la période

plt.figure(figsize=(10,6))
plt.plot(df_cac.index, df_cac["Close"], color="red", label="Close")
plt.title(f"Évolution du CAC40 Close sur une période")
plt.xlabel("Date")
plt.ylabel("Close")
plt.grid(True)
plt.savefig("./graph_cac40_close.jpg", dpi=300, bbox_inches='tight')
plt.show()



### zoom sur les valeurs intéressantes 
plt.figure(figsize=(10,6))
plt.plot(df_cac.index, df_cac["Close"], color="blue", label="Close")
plt.title(f"Évolution du CAC40 Close sur une période version zoomé")
plt.xlabel("Date")
plt.ylabel("Close")
plt.ylim(980, 1020) 
plt.grid(True)
plt.savefig("./graph_cac40_close_zoom.jpg", dpi=300, bbox_inches='tight')
plt.show()

### graphique avec les prix, le volume et la volatilité
df_cac["Volatility"]=df_cac["High"]-df_cac["Low"]
correlation=df_cac[["Volume","Close","Volatility"]].corr()

plt.figure(figsize=(6,5))
plt.imshow(correlation, cmap="coolwarm", interpolation="nearest")
plt.colorbar(label="Corrélation")
plt.xticks(range(len(correlation.columns)),correlation.columns)
plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Graphique de corrélation (Volume, Close, Volatilité)")
plt.tight_layout()
plt.savefig("./graph_correlation.jpg", dpi=300, bbox_inches='tight')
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
plt.savefig("./graph_rendement.jpg", dpi=300, bbox_inches='tight')
plt.show()


df_cac.to_csv('./clean_data.csv')

# 2. Détection d’anomalies

##Moyenne mobile et quantile
moyenne_mobile_rendement = df_cac["Return"].rolling(20).mean()
ecart_type_rendement = df_cac["Return"].rolling(20).std()
df_cac['Return_Anomaly'] = (
    (df_cac["Return"] > moyenne_mobile_rendement + 3 * ecart_type_rendement) |
    (df_cac["Return"] < moyenne_mobile_rendement - 3 * ecart_type_rendement)
)

Q1 = df_cac["Return"].quantile(0.25)
Q3 = df_cac["Return"].quantile(0.75)
IQR = Q3 - Q1

df_cac['Return_Quantile_Anomaly'] = ~(
    (df_cac["Return"] >= Q1 - 1.5 * IQR) &
    (df_cac["Return"] <= Q3 + 1.5 * IQR)
)
print(moyenne_mobile_rendement)
print(ecart_type_rendement)
print(df_cac['Return_Anomaly'])

moyenne_mobile_volatilite = df_cac["Volatility"].rolling(20).mean()
ecart_type_volatilite = df_cac["Volatility"].rolling(20).std()
df_cac["Volatility_Anomaly"] = (
    (df_cac["Volatility"] > moyenne_mobile_volatilite + 3 * ecart_type_volatilite) |
    (df_cac["Volatility"] < moyenne_mobile_volatilite - 3 * ecart_type_volatilite)
)

Q1 = df_cac["Volatility"].quantile(0.25)
Q3 = df_cac["Volatility"].quantile(0.75)
IQR = Q3 - Q1

df_cac['Volatility_Quantile_Anomaly'] = ~(
    (df_cac["Volatility"] >= Q1 - 1.5 * IQR) &
    (df_cac["Volatility"] <= Q3 + 1.5 * IQR)
)

print(moyenne_mobile_volatilite)
print(ecart_type_volatilite)
print(df_cac["Volatility_Anomaly"])

moyenne_mobile_volume = df_cac["Volume"].rolling(20).mean()
ecart_type_volume = df_cac["Volume"].rolling(20).std()
df_cac["Volume_Anomaly"]  = (
    (df_cac["Volume"] > moyenne_mobile_volume + 3 * ecart_type_volume) |
    (df_cac["Volume"] < moyenne_mobile_volume - 3 * ecart_type_volume)
)

Q1 = df_cac["Volume"].quantile(0.25)
Q3 = df_cac["Volume"].quantile(0.75)
IQR = Q3 - Q1

df_cac['Volume_Quantile_Anomaly'] = ~(
    (df_cac["Volume"] >= Q1 - 1.5 * IQR) &
    (df_cac["Volume"] <= Q3 + 1.5 * IQR)
)

print(moyenne_mobile_volume)
print(ecart_type_volume)
print(df_cac["Volume_Anomaly"])

plt.figure(figsize=(14,5))
plt.plot(df_cac.index, df_cac['Close'], label='Close CAC40')
plt.scatter(df_cac.index[df_cac['Return_Anomaly']], df_cac['Close'][df_cac['Return_Anomaly']],
            color='red', label='Anomalies Rendement')
plt.scatter(df_cac.index[df_cac['Return_Quantile_Anomaly']], df_cac['Close'][df_cac['Return_Quantile_Anomaly']],
            color='red', label='Anomalies Rendement Quantile')

plt.scatter(df_cac.index[df_cac['Volume_Anomaly']], df_cac['Close'][df_cac['Volume_Anomaly']],
            color='orange', label='Anomalies Volume')
plt.scatter(df_cac.index[df_cac['Volume_Quantile_Anomaly']], df_cac['Close'][df_cac['Volume_Quantile_Anomaly']],
            color='orange', label='Anomalies Volume Quantile')
plt.scatter(df_cac.index[df_cac['Volatility_Anomaly']], df_cac['Close'][df_cac['Volatility_Anomaly']],
            color='purple', label='Anomalies Volatilité')
plt.scatter(df_cac.index[df_cac['Volatility_Quantile_Anomaly']], df_cac['Close'][df_cac['Volatility_Quantile_Anomaly']],
            color='purple', label='Anomalies Volatilité Quantile')
plt.legend()
plt.title("CAC40 close avec anomalies détectées (rendement, volume, volatilité)")
plt.xlabel("Date")
plt.ylabel("Close")
plt.savefig("./graph_anomalies.jpg", dpi=300, bbox_inches='tight')
plt.show()

## zoom sur les anomalies plus proche de la moyenne
plt.figure(figsize=(14,5))
plt.plot(df_cac.index, df_cac['Close'], label='Close CAC40')
plt.scatter(df_cac.index[df_cac['Return_Anomaly']], df_cac['Close'][df_cac['Return_Anomaly']],
            color='red', label='Anomalies Rendement')
plt.scatter(df_cac.index[df_cac['Return_Quantile_Anomaly']], df_cac['Close'][df_cac['Return_Quantile_Anomaly']],
            color='red', label='Anomalies Rendement Quantile')

plt.scatter(df_cac.index[df_cac['Volume_Anomaly']], df_cac['Close'][df_cac['Volume_Anomaly']],
            color='orange', label='Anomalies Volume')
plt.scatter(df_cac.index[df_cac['Volume_Quantile_Anomaly']], df_cac['Close'][df_cac['Volume_Quantile_Anomaly']],
            color='orange', label='Anomalies Volume Quantile')
plt.scatter(df_cac.index[df_cac['Volatility_Anomaly']], df_cac['Close'][df_cac['Volatility_Anomaly']],
            color='purple', label='Anomalies Volatilité')
plt.scatter(df_cac.index[df_cac['Volatility_Quantile_Anomaly']], df_cac['Close'][df_cac['Volatility_Quantile_Anomaly']],
            color='purple', label='Anomalies Volatilité Quantile')
plt.legend()
plt.title("CAC40 close avec anomalies détectées (rendement, volume, volatilité)")
plt.xlabel("Date")
plt.ylabel("Close")
plt.ylim(980, 1020) 
plt.savefig("./graph_anomalies_zoom.jpg", dpi=300, bbox_inches='tight')
plt.show()



## histograme anomalies
#rendement
plt.hist(df_cac["Return"].dropna(), bins=50, color='black', alpha=0.5, label='Rendement')

anomalies_return = df_cac.loc[df_cac["Return_Anomaly"], "Return"]
plt.hist(anomalies_return, bins=50, color='red', alpha=0.7, label='Anomalies Rendement')

plt.title("Histogramme des rendements journaliers avec anomalies")
plt.xlabel("Rendement")
plt.ylabel("Fréquence")
plt.legend()

plt.ylim(0, 5) 
plt.grid(True, alpha=0.3)
plt.savefig("./graph_anomalies_rendement.jpg", dpi=300, bbox_inches='tight')
plt.show()

#volatilité
plt.hist(df_cac["Volatility"].dropna(), bins=50, color='red', alpha=0.5, label='Volatilité')

anomalies_volatility = df_cac.loc[df_cac["Volatility_Anomaly"], "Volatility"]
plt.hist(anomalies_volatility, bins=50, color='black', alpha=0.7, label='Anomalies Volatilité')

plt.title("Histogramme de la volatilité journalière avec anomalies")
plt.xlabel("Volatilité")
plt.ylabel("Fréquence")
plt.legend()

plt.grid(True, alpha=0.3)
plt.savefig("./graph_anomalies_volatilite.jpg", dpi=300, bbox_inches='tight')
plt.show()

#volume
plt.hist(df_cac["Volume"].dropna(), bins=50, color='red', alpha=0.5, label='Volume')

anomalies_volume = df_cac.loc[df_cac["Volume_Anomaly"], "Volume"]
plt.hist(anomalies_volume, bins=50, color='black', alpha=0.7, label='Anomalies Volume')

plt.title("Histogramme des volumes journaliers avec anomalies")
plt.xlabel("Volume")
plt.ylabel("Fréquence")
plt.legend()

plt.grid(True, alpha=0.3)
plt.savefig("./graph_anomalies_volumes.jpg", dpi=300, bbox_inches='tight')
plt.show()

## comparaison avec le 2eme jeu de données
## nettoyage du jeu de donnée n2
df_sto = pd.read_parquet("./sto.parquet" )

df_sto["Open"]=pd.to_numeric(df_sto["Open"], errors="coerce").astype("float32")
df_sto["Close"]=pd.to_numeric(df_sto["Close"], errors="coerce").astype("float32")
df_sto["Volume"]=pd.to_numeric(df_sto["Volume"], errors="coerce").astype("float32")
df_sto["High"]=pd.to_numeric(df_sto["High"], errors="coerce").astype("float32")
df_sto["Low"]=pd.to_numeric(df_sto["Low"], errors="coerce").astype("float32")

df_sto = df_sto.dropna()

clean_df_sto=df_sto.dropna()
clean_df_sto=clean_df_sto.dropna(axis=1,how="all")
clean_df_sto=clean_df_sto.drop_duplicates()

missing_values = pd.concat([df_sto, clean_df_sto]).drop_duplicates(keep=False)
missing_values.to_csv('./missing_duplicates_values_sto.csv')

df_sto=clean_df_sto

df_sto = df_sto[(df_sto["Open"] > 0) ]
df_sto = df_sto[(df_sto["Close"] > 0) ]
df_sto = df_sto[(df_sto["High"] > 0) ]
df_sto = df_sto[(df_sto["Low"] > 0) ]
df_sto = df_sto[(df_sto["Volume"] > 0) ]

df_sto.to_csv('./clean_sto.csv')


print(df_sto.head())
print(df_sto.info())

df_sto["Return"] = df_sto["Close"].pct_change()
df_sto["Volatility"]=df_sto["High"]-df_sto["Low"]


min_len = min(len(df_cac), len(df_sto))
df_cac = df_cac.iloc[:min_len]
df_sto = df_sto.iloc[:min_len]



#visualisation close
plt.figure(figsize=(10,6))
plt.plot(df_sto.index, df_sto["Close"], color="red", label="Close")
plt.title(f"Évolution du STO Close sur une période")
plt.xlabel("Index")
plt.ylabel("Close")
plt.grid(True)
plt.savefig("./graph_sto.jpg", dpi=300, bbox_inches='tight')
plt.show()

#comparaison close/rendement/volatilité
plt.figure(figsize=(12,5))
plt.plot(df_cac["Close"].reset_index(drop=True), label="CAC40 Close", color='blue')
plt.plot(df_sto["Close"].reset_index(drop=True), label="STO Close", color='green', alpha=0.7)
plt.title("Comparaison des cours (Close) sans dates")
plt.xlabel("Index (ordre des observations)")
plt.ylabel("Close")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("./graph_comparaison_close.jpg", dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(12,5))
plt.plot(df_cac["Return"].reset_index(drop=True), label="CAC40 Return", color='blue')
plt.plot(df_sto["Return"].reset_index(drop=True), label="STO Return", color='green', alpha=0.7)
plt.title("Comparaison des rendements (Return) sans dates")
plt.xlabel("Index (ordre des observations)")
plt.ylabel("Rendement")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("./graph_comparaison_rendement.jpg", dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(12,5))
plt.plot(df_cac["Volume"].reset_index(drop=True), label="CAC40 Volume", color='orange')
plt.plot(df_sto["Volume"].reset_index(drop=True), label="STO Volume", color='purple', alpha=0.7)
plt.title("Comparaison des volumes sans dates")
plt.xlabel("Index (ordre des observations)")
plt.ylabel("Volume")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("./graph_comparaison_volume.jpg", dpi=300, bbox_inches='tight')
plt.show()


plt.figure(figsize=(12,5))
plt.plot(df_cac["Volatility"].reset_index(drop=True), label="CAC40 Volatility", color='orange')
plt.plot(df_sto["Volatility"].reset_index(drop=True), label="STO Volatility", color='purple', alpha=0.7)
plt.title("Comparaison des volatilité sans dates")
plt.xlabel("Index (ordre des observations)")
plt.ylabel("Volatilité")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("./graph_comparaison_volatilite.jpg", dpi=300, bbox_inches='tight')
plt.show()


###nettoyage des anomalies 
df_clean = df_cac[~(df_cac["Return_Anomaly"] | df_cac["Return_Quantile_Anomaly"])].copy()

print(" Données nettoyées: ",len(df_cac) - len(df_clean) )

anomalies = pd.concat([df_cac, df_clean]).drop_duplicates(keep=False)
anomalies.to_csv('./anomalies.csv')

df_cac=df_clean.copy()

df_clean.to_csv('./clean_after_anomalies.csv')

plt.figure(figsize=(10,6))
plt.plot(df_cac.index, df_cac["Close"], color="red", label="Close")
plt.title(f"Évolution du CAC40 Close sur une période (sans anomalies)")
plt.xlabel("Date")
plt.ylabel("Close")
plt.grid(True)
plt.savefig("./graph_close_without_anomalies.jpg", dpi=300, bbox_inches='tight')
plt.show()


# 3. Phase d’analyse statistique

df_cac["MA_10"] = df_cac["Close"].rolling(window=10).mean()
df_cac["MA_20"] = df_cac["Close"].rolling(window=20).mean()
df_cac["Momentum_20"] = df_cac["Close"] - df_cac["Close"].shift(20)

df_cac.to_parquet('./cac40_analyse.parquet')

##règle
df_cac["Prediction"] = ((df_cac["MA_10"] > df_cac["MA_20"]) & (df_cac["Momentum_20"] > 0))
print(df_cac["Prediction"])
##réalité
df_cac["Actual"] = (df_cac["Close"].diff() > 0)
print(df_cac["Actual"])
## accuracy
valid_idx = df_cac["Prediction"].notna() & df_cac["Actual"].notna()
accuracy = (df_cac.loc[valid_idx, "Prediction"] == df_cac.loc[valid_idx, "Actual"]).mean()
print("Accuracy :", accuracy*100 ,"%")


plt.figure(figsize=(14,6))
plt.plot(df_cac.index, df_cac['Close'], label='Close CAC40', color='blue')
plt.scatter(df_cac.index[df_cac["Prediction"]==1], df_cac["Close"][df_cac["Prediction"]==1], 
            color='green', marker='^', label='Prédiction Hausse')
plt.scatter(df_cac.index[df_cac["Prediction"]==0], df_cac["Close"][df_cac["Prediction"]==0], 
            color='red', marker='v', label='Prédiction Baisse')
plt.title("Prédictions de hausse/baisse du CAC40 grâce MA + Momentum")
plt.xlabel("Date")
plt.ylabel("Close")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("./graph_prediction.jpg", dpi=300, bbox_inches='tight')
plt.show()


# 4. Prédiction avec du Machine Learning

df_cac['EMA_5'] = df_cac['Close'].ewm(span=5, adjust=False).mean()
df_cac['ROC_5'] = df_cac['Close'].pct_change(5)
df_cac['Volatility_5'] = df_cac['Close'].pct_change().rolling(5).std()
df_cac['High_Low_Range'] = df_cac['High'] - df_cac['Low']
df_cac['Volume_SMA_5'] = df_cac['Volume'].rolling(5).mean()
df_cac['Volume_SMA_10'] = df_cac['Volume'].rolling(10).mean()
df_cac["MA_5"] = df_cac["Close"].rolling(window=5).mean()
df_cac["Momentum_5"] = df_cac["Close"] - df_cac["Close"].shift(5)

df_cac['Target'] = np.where(df_cac['Close'].shift(-1) > df_cac['Close'], 1, 0)

features = ['MA_5','MA_20','EMA_5','Momentum_5','ROC_5','Volatility_5','High_Low_Range','Volume_SMA_5','Volume_SMA_10']

X = df_cac[features]
y = df_cac['Target']
## on split 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
## on entraine 
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
## on predit
y_pred = model.predict(X_test)

accuracy_ml = accuracy_score(y_test, y_pred) * 100
print("Précision : ", accuracy_ml, "%")

df_test = df_cac.iloc[len(X_train):].copy()
df_test['Prediction'] = y_pred

plt.figure(figsize=(14,6))
plt.plot(df_test.index, df_test['Close'], label='Cours réel (Close)', color='blue')
plt.scatter(df_test.index[df_test['Prediction'] == 1],
            df_test['Close'][df_test['Prediction'] == 1],
            color='green', label='Prévision : Hausse', marker='^')
plt.scatter(df_test.index[df_test['Prediction'] == 0],
            df_test['Close'][df_test['Prediction'] == 0],
            color='red', label='Prévision : Baisse', marker='v')
plt.title("Prédictions du modèle RandomForestClassifier sur le CAC40")
plt.xlabel("Date")
plt.ylabel("Cours de clôture (Close)")
plt.legend()
plt.grid(True, alpha=0.5)
plt.savefig("./graph_machine_learning.jpg", dpi=300, bbox_inches='tight')
plt.show()

