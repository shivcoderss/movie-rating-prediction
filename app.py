import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="IMDb India Movie Ratings", layout="wide")

# -----------------------
# 1️⃣ Data Preparation
# -----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("IMDb Movies India.csv", encoding="latin1")
    # basic cleaning
    df = df.drop(columns=['Name','Actor 2','Actor 3']).dropna().drop_duplicates()
    df['Year'] = df['Year'].apply(lambda x: int(str(x).strip('()')))
    df['Duration'] = df['Duration'].str.split().str[0].astype(int)
    for i in range(1,4):
        df[f'Genre{i}'] = df['Genre'].str.split(',').str[i-1]
    df = df.fillna(0)
    for g in ['Genre1','Genre2','Genre3']:
        df[g],_ = pd.factorize(df[g])
    df['Votes'] = df['Votes'].str.replace(',','').astype(int)
    df['MovieAge'] = 2024 - df['Year']
    df['DirectorPopularity'] = df['Director'].map(df['Director'].value_counts())
    df['ActorPopularity']    = df['Actor 1'].map(df['Actor 1'].value_counts())
    df['LogVotes'] = np.log1p(df['Votes'])
    df['DirectorAvgRating'] = df.groupby('Director')['Rating'].transform('mean')
    df['ActorAvgRating']    = df.groupby('Actor 1')['Rating'].transform('mean')
    # mean encodings
    for g in ['Genre1','Genre2','Genre3']:
        df[f'{g} encoded'] = round(df.groupby(g)['Rating'].transform('mean'),1)
    df['Votes encoded']  = round(df.groupby('Votes')['Rating'].transform('mean'),1)
    df['Director encoded']= round(df.groupby('Director')['Rating'].transform('mean'),1)
    df['Actor 1 encoded']= round(df.groupby('Actor 1')['Rating'].transform('mean'),1)
    return df

data = load_data()

@st.cache_resource
def train_model(df):
    X = df.drop(columns=['Rating','Genre','Genre1','Genre2','Genre3','Votes','Director','Actor 1'])
    y = df['Rating'].round(1)
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.1,random_state=50)
    model = RandomForestRegressor(n_estimators=100, random_state=50)
    model.fit(X_train,y_train)
    return model, X.columns

model, feature_cols = train_model(data)

# -----------------------
# 2️⃣ Sidebar Navigation
# -----------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Data Analysis", "Prediction"])

# -----------------------
# 3️⃣ Data Analysis Page
# -----------------------
if page == "Data Analysis":
    st.title("📊 Exploratory Data Analysis")

    st.subheader("Dataset Overview")
    st.write(f"**Rows:** {data.shape[0]}  |  **Columns:** {data.shape[1]}")
    st.dataframe(data.head(10))

    st.subheader("Basic Statistics")
    st.write(data.describe())

    st.subheader("Rating Distribution")
    fig, ax = plt.subplots()
    sns.histplot(data['Rating'], bins=20, kde=True, ax=ax, color="skyblue")
    ax.set_xlabel("IMDb Rating")
    st.pyplot(fig)

    st.subheader("Duration vs Rating")
    fig, ax = plt.subplots()
    sns.scatterplot(x="Duration", y="Rating", data=data, ax=ax, color="orange")
    st.pyplot(fig)

    st.subheader("Ratings by Year")
    fig, ax = plt.subplots(figsize=(12,5))
    sns.boxplot(x="Year", y="Rating", data=data, ax=ax)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    corr = data.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)

# -----------------------
# 4️⃣ Prediction Page
# -----------------------
if page == "Prediction":
    st.title("🎬 IMDb Rating Predictor")

    st.markdown("Enter numeric feature values to predict the movie's IMDb rating.")
    user_vals = {}
    for col in feature_cols:
        user_vals[col] = st.number_input(col, min_value=0.0, value=0.0, step=1.0)

    if st.button("Predict Rating"):
        input_df = pd.DataFrame([user_vals])
        rating = model.predict(input_df)[0]
        st.success(f"⭐ Predicted IMDb Rating: **{rating:.1f} / 10**")
