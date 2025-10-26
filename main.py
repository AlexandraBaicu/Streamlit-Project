import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
import statsmodels.api as sm

st.set_page_config(page_title="Analiza Samsung România", layout="wide")
st.title("Analiza Samsung în România")
st.markdown("Această aplicație analizează performanța produselor Samsung în funcție de județ.")

def load_data():
    df = pd.read_csv("date/date_samsung.csv")
    gdf = gpd.read_file("date/ro_judete_poligon.geojson")

    st.subheader("🔍 Verificare și completare valori lipsă")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        st.success("✅ Nu există valori lipsă.")
    else:
        st.warning("⚠️ Valori lipsă detectate:")
        st.dataframe(missing[missing > 0])
        tratare = st.radio("Vrei să le completezi?", ["Da", "Nu"], index=0)

        if tratare == "Da":
            metoda = st.selectbox("Metodă completare numerică:", ["Media", "Mediana", "Cea mai frecventă", "KNN"])
            numeric_cols = df.select_dtypes(include=["number"]).columns
            categorical_cols = df.select_dtypes(include=["object"]).columns

            if metoda == "KNN":
                num_imputer = KNNImputer(n_neighbors=3)
            else:
                strat = {"Media": "mean", "Mediana": "median", "Cea mai frecventă": "most_frequent"}[metoda]
                num_imputer = SimpleImputer(strategy=strat)

            df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])
            cat_imputer = SimpleImputer(strategy="most_frequent")
            df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])
            st.success("✔️ Valorile lipsă au fost completate.")
        else:
            st.info("Datele conțin în continuare valori lipsă.")

    df["Județ"] = df["Județ"].str.upper()
    gdf["Județ"] = gdf["name"].str.upper()
    return df, gdf

dict_regiuni = {
    'ALBA': 'Centru',
    'ARAD': 'Vest',
    'ARGEȘ': 'Sud-Muntenia',
    'BACĂU': 'Nord-Est',
    'BIHOR': 'Vest',
    'BISTRIȚA-NĂSĂUD': 'Nord-Vest',
    'BOTOȘANI': 'Nord-Est',
    'BRAȘOV': 'Centru',
    'BRĂILA': 'Sud-Est',
    'BUZĂU': 'Sud-Est',
    'CARAȘ-SEVERIN': 'Vest',
    'CĂLĂRAȘI': 'Sud-Muntenia',
    'CLUJ': 'Nord-Vest',
    'CONSTANȚA': 'Sud-Est',
    'COVASNA': 'Centru',
    'DÂMBOVIȚA': 'Sud-Muntenia',
    'DOLJ': 'Sud-Vest Oltenia',
    'GALAȚI': 'Sud-Est',
    'GIURGIU': 'Sud-Muntenia',
    'GORJ': 'Sud-Vest Oltenia',
    'HARGHITA': 'Centru',
    'HUNEDOARA': 'Vest',
    'IALOMIȚA': 'Sud-Muntenia',
    'IAȘI': 'Nord-Est',
    'ILFOV': 'București-Ilfov',
    'MARAMUREȘ': 'Nord-Vest',
    'MEHEDINȚI': 'Sud-Vest Oltenia',
    'MUREȘ': 'Centru',
    'NEAMȚ': 'Nord-Est',
    'OLT': 'Sud-Vest Oltenia',
    'PRAHOVA': 'Sud-Muntenia',
    'SATU MARE': 'Nord-Vest',
    'SĂLAJ': 'Nord-Vest',
    'SIBIU': 'Centru',
    'SUCEAVA': 'Nord-Est',
    'TELEORMAN': 'Sud-Muntenia',
    'TIMIȘ': 'Vest',
    'TULCEA': 'Sud-Est',
    'VÂLCEA': 'Sud-Vest Oltenia',
    'VASLUI': 'Nord-Est',
    'VRANCEA': 'Nord-Est',
    'BUCUREȘTI': 'București-Ilfov'
}

df, gdf = load_data()

df['Regiune'] = df['Județ'].map(dict_regiuni)
neidentificate = df[df['Regiune'].isnull()]['Județ'].unique()
if len(neidentificate) > 0:
    st.warning(f"Județe fără regiune definită: {neidentificate}")

# Agregare pe regiuni
rezultat_regiuni = df.groupby('Regiune').agg({
    'Venit Mediu (RON)': 'mean',
    'Vânzări Samsung 2024 (mii RON)': 'sum',
    'Număr magazine Samsung': 'mean',
    'Număr service-uri Samsung': 'mean',
    'Competitori principali (număr)': 'mean'
}).reset_index()

st.subheader("Analiză agregată pe regiuni")
st.dataframe(rezultat_regiuni)

# Grafic vânzări pe regiuni
import plotly.express as px
fig = px.bar(
    rezultat_regiuni,
    x='Regiune',
    y='Vânzări Samsung 2024 (mii RON)',
    title='Vânzări Samsung 2024 pe regiuni',
    labels={'Vânzări Samsung 2024 (mii RON)': 'Vânzări totale (mii RON)'},
    color='Vânzări Samsung 2024 (mii RON)'
)
fig.update_layout(xaxis_tickangle=-45)
st.plotly_chart(fig)

# Filtrare regiuni cu venit peste medie
media_venit = rezultat_regiuni['Venit Mediu (RON)'].mean()
regiuni_filtrate = rezultat_regiuni[rezultat_regiuni['Venit Mediu (RON)'] > media_venit].copy()
st.markdown(f"### Regiuni cu venit mediu peste medie: {list(regiuni_filtrate['Regiune'])}")

# Scalare pentru clusterizare
scaler = StandardScaler()
X_scaled = scaler.fit_transform(regiuni_filtrate[['Venit Mediu (RON)', 'Vânzări Samsung 2024 (mii RON)', 'Număr magazine Samsung']])

# Clusterizare KMeans
max_clusters = min(5, len(regiuni_filtrate))
if max_clusters < 2:
    st.warning("Nu sunt suficiente regiuni pentru clusterizare.")
else:
    if max_clusters == 2:
        k = 2
        st.info("Numărul de clustere este setat automat la 2.")
    else:
        k = st.slider("Alege numărul de clustere pentru KMeans", 2, max_clusters, 2)

    kmeans = KMeans(n_clusters=k, random_state=42)
    regiuni_filtrate['Cluster'] = kmeans.fit_predict(X_scaled)

    st.subheader("Clusterizare regiuni cu venit peste medie")
    st.dataframe(regiuni_filtrate)

    # Grafic clusterizare
    fig2, ax2 = plt.subplots()
    scatter = ax2.scatter(
        X_scaled[:, 0], X_scaled[:, 1],
        c=regiuni_filtrate['Cluster'],
        cmap='viridis',
        s=100,
        alpha=0.7
    )
    ax2.set_xlabel('Venit Mediu (Z-score)')
    ax2.set_ylabel('Vânzări Samsung (Z-score)')
    ax2.set_title('Clusterizare regiuni cu venit peste medie')
    legend1 = ax2.legend(*scatter.legend_elements(), title="Cluster")
    ax2.add_artist(legend1)
    st.pyplot(fig2)

# Codificare variabile categorice
categorical_cols = df.select_dtypes(include="object").columns.tolist()
encoding_method = st.radio("🔢 Alege metoda de codificare:", ["One-Hot Encoding", "Label Encoding"])
df_encoded = df.copy()

if encoding_method == "One-Hot Encoding":
    df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols)
    st.success("✔️ One-Hot encoding aplicat.")
else:
    label_encoder = LabelEncoder()
    for col in categorical_cols:
        df_encoded[col] = label_encoder.fit_transform(df_encoded[col])
    st.success("✔️ Label encoding aplicat.")

st.write("📊 Exemplu date codificate:")
st.dataframe(df_encoded.head())

# Detectare și tratare outlieri
st.subheader("🚨 Detectare și tratare outlieri")
numeric_cols = df.select_dtypes(include="number").columns
selected_col = st.selectbox("Alege o coloană numerică pentru analiză outlieri:", numeric_cols)

Q1 = df[selected_col].quantile(0.25)
Q3 = df[selected_col].quantile(0.75)
IQR = Q3 - Q1
low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

outliers = df[(df[selected_col] < low) | (df[selected_col] > high)]
st.markdown(f"📌 {len(outliers)} outlieri detectați în `{selected_col}`.")

if not outliers.empty:
    if st.checkbox("🧹 Elimină outlierii detectați"):
        df = df[(df[selected_col] >= low) & (df[selected_col] <= high)]
        st.success("Outlierii au fost eliminați.")
    else:
        st.info("Outlierii sunt păstrați.")
else:
    st.success("✅ Nu au fost detectate outlieri.")

# Scalare variabile numerice
st.subheader("📐 Scalarea variabilelor numerice")
numeric_cols_final = df_encoded.select_dtypes(include="number").columns.tolist()
scaling_method = st.radio("Alege metoda de scalare:", ["Standardizare (Z-score)", "Normalizare (Min-Max)"])
scaler = StandardScaler() if "Standardizare" in scaling_method else MinMaxScaler()

df_scaled = df_encoded.copy()
df_scaled[numeric_cols_final] = scaler.fit_transform(df_encoded[numeric_cols_final])

st.write("Exemplu date scalate:")
st.dataframe(df_scaled.head())

st.subheader("📈 Analiză regresie multiplă (Statsmodels)")

# Selectăm automat variabilele socio-economice
target_var = 'Vânzări Samsung 2024 (mii RON)'
socio_economic_vars = [
    'Venit Mediu (RON)',
    'Populație (mii)',
    'Număr magazine Samsung',
    'Număr service-uri Samsung',
    'Competitori principali (număr)'
]

# Verificăm că toate coloanele sunt disponibile
available_vars = [v for v in socio_economic_vars if v in df.columns]

if target_var in df.columns and len(available_vars) >= 2:

    # Pregătirea datelor
    X = df[available_vars]
    y = df[target_var]

    # Adăugare constantă
    X = sm.add_constant(X)

    # Model regresie
    model = sm.OLS(y, X).fit()


    # Grafic coeficienți
    coef_df = pd.DataFrame({
        'Variabilă': model.params.index,
        'Coeficient': model.params.values,
        'p-value': model.pvalues
    }).set_index('Variabilă')

    st.markdown("### 📌 Coeficienți regresie (cu semnificație statistică)")
    st.dataframe(coef_df)

    fig_coef, ax_coef = plt.subplots()
    coef_df["Coeficient"].drop("const").plot(kind="barh", ax=ax_coef, color="darkcyan")
    ax_coef.set_title("Influența variabilelor socio-economice")
    ax_coef.axvline(0, color="black", linestyle="--")
    st.pyplot(fig_coef)

else:
    st.warning("Date insuficiente pentru a realiza regresia multiplă.")

st.subheader("Simulare vânzări Samsung pe baza condițiilor socio-economice")

# Formular pentru input utilizator
with st.form("form_predictie"):
    venit = st.number_input("💰 Venit Mediu (RON)", min_value=1000.0, max_value=10000.0, value=5000.0)
    populatie = st.number_input("👥 Populație (mii)", min_value=100.0, max_value=3000.0, value=500.0)
    magazine = st.number_input("🏬 Număr magazine Samsung", min_value=0, max_value=20, value=5)
    service = st.number_input("🛠️ Număr service-uri Samsung", min_value=0, max_value=20, value=3)
    competitori = st.number_input("⚔️ Competitori principali (număr)", min_value=0, max_value=20, value=5)
    submit = st.form_submit_button("🔎 Estimează vânzările")

# Dacă utilizatorul apasă pe buton
if submit:
    # Pregătire input pentru model
    input_data = pd.DataFrame({
        'const': [1],  # intercept
        'Venit Mediu (RON)': [venit],
        'Populație (mii)': [populatie],
        'Număr magazine Samsung': [magazine],
        'Număr service-uri Samsung': [service],
        'Competitori principali (număr)': [competitori]
    })

    try:
        predictie = model.predict(input_data)[0]
        st.success(f"📈 Vânzări Samsung estimate: **{predictie:,.2f} RON**")
    except Exception as e:
        st.error(f"❌ Eroare la predicție: {e}")



# Detalii județ
st.subheader("🔍 Detalii județ")
selected = st.selectbox("Alege un județ:", df["Județ"].sort_values())
row = df[df["Județ"] == selected].iloc[0]

st.markdown(f"""
**📍 Județ selectat:** `{selected}`  
- Populație: **{row['Populație (mii)']} mii**  
- Venit mediu: **{row['Venit Mediu (RON)']} RON**  
- Vânzări Samsung: **{row['Vânzări Samsung 2024 (mii RON)']} mii RON**  
- Magazine Samsung: **{row['Număr magazine Samsung']}**  
- Service-uri Samsung: **{row['Număr service-uri Samsung']}**  
- Competiție: **{row['Competitori principali (număr)']}**
""")

# Top județe după vânzări
st.subheader("📉 Top județe după vânzări")
top = df.sort_values("Vânzări Samsung 2024 (mii RON)", ascending=False)
fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(top["Județ"], top["Vânzări Samsung 2024 (mii RON)"], color="dodgerblue")
ax1.set_ylabel("Vânzări (mii RON)")
ax1.set_title("Top județe - Vânzări Samsung")
plt.xticks(rotation=90)
st.pyplot(fig1)

# Hartă indicatori pe județe
st.subheader("🗺️ Harta indicatorilor pe județe")
merged = gdf.merge(df, on="Județ")
variabila = st.selectbox("🔶 Selectează indicatorul:", [
    "Vânzări Samsung 2024 (mii RON)",
    "Venit Mediu (RON)",
    "Populație (mii)",
    "Număr magazine Samsung",
    "Număr service-uri Samsung",
    "Competitori principali (număr)"
])

fig2, ax2 = plt.subplots(figsize=(10, 10), facecolor="white")
gdf.plot(ax=ax2, edgecolor="lightgray", facecolor="white", linewidth=0.6)
merged.plot(column=variabila, cmap="YlOrRd", legend=True, ax=ax2, edgecolor="black", linewidth=1)
ax2.set_title(f"{variabila} pe județe", fontsize=14)
ax2.axis("off")
st.pyplot(fig2)

# Export date finale
st.subheader("📥 Descarcă datele finale")
st.download_button("⬇️ Descarcă CSV cu datele scalate",
                   data=df_scaled.to_csv(index=False).encode("utf-8"),
                   file_name="samsung_date_final.csv",
                   mime="text/csv")
