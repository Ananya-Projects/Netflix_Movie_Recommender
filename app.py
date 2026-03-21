import streamlit as st
import pickle
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(
    page_title="Netflix Recommender",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS (Netflix UI)
st.markdown("""
<style>

/* Remove top spacing */
.block-container {
    padding-top: 0rem;
    padding-bottom: 2rem;
}

/* Hide header & footer */
header {visibility: hidden;}
footer {visibility: hidden;}

/* Background */
[data-testid="stAppViewContainer"] {
    background-color: #141414;
    color: white;
}

/* Title */
h1 {
    text-align: center;
    color: #E50914;
    font-size: 50px;
}

/* Button */
.stButton>button {
    background-color: #E50914;
    color: white;
    border-radius: 8px;
    height: 3em;
    width: 160px;
    font-size: 18px;
}

/* Dropdown */
.stSelectbox label {
    font-size: 20px;
    color: white;
}

/* Text center */
.stMarkdown {
    text-align: center;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1>🎬 Netflix Movie Recommender</h1>", unsafe_allow_html=True)
st.markdown(
    "<h4 style='text-align: center;'>Find movies similar to your favorite ones 🍿</h4>",
    unsafe_allow_html=True
)

# Load data
movies = pickle.load(open('movies.pkl', 'rb'))

# Create similarity on runtime
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()
similarity = cosine_similarity(vectors)

# TMDB API Key
# API_KEY = "d6c512e7f02835766d7149a7c80624ec"
API_KEY = st.secrets["API_KEY"]

# Fetch poster
def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&language=en-US"
        data = requests.get(url, timeout=5).json()

        poster_path = data.get("poster_path")

        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path
        else:
            return "https://via.placeholder.com/500x750?text=No+Poster"
    except:
        return "https://via.placeholder.com/500x750?text=No+Poster"

# Recommendation function
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(list(enumerate(distances)),
                         reverse=True,
                         key=lambda x: x[1])[1:6]

    recommended_movies = []
    recommended_posters = []

    for i in movies_list:
        movie_id = movies.iloc[i[0]].movie_id
        recommended_movies.append(movies.iloc[i[0]].title)
        recommended_posters.append(fetch_poster(movie_id))

    return recommended_movies, recommended_posters

# View selector (Responsive)
view_option = st.radio(
    "Choose View",
    ["Desktop 💻", "Mobile 📱"],
    horizontal=True
)

is_mobile = True if view_option == "Mobile 📱" else False

# Movie selection
st.markdown("### Select a Movie")

selected_movie_name = st.selectbox(
    "Select a Movie",
    movies['title'].values,
    label_visibility="collapsed"
)

# Recommend button
if st.button("Recommend 🍿"):

    names, posters = recommend(selected_movie_name)

    st.markdown("## 🎥 Recommended Movies")

    # Layout control
    cols_per_row = 1 if is_mobile else 5

    for i in range(0, len(names), cols_per_row):
        cols = st.columns(cols_per_row)

        for j in range(cols_per_row):
            if i + j < len(names):
                with cols[j]:
                    st.image(posters[i+j], use_container_width=True)
                    st.markdown(
                        f"<p style='text-align:center; color:white;'>{names[i+j]}</p>",
                        unsafe_allow_html=True
                    )
