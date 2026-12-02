import json
import os
import time
import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

features = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]


@st.cache_resource
def load_model():
    data = pd.read_csv("clean_tracks.csv")
    scaler = StandardScaler()
    X = scaler.fit_transform(data[features])
    nn = NearestNeighbors(n_neighbors=1001, metric="cosine",
                          algorithm="brute").fit(X)
    return data, scaler, nn, X


data, scaler, nn, Xall = load_model()


@st.cache_resource
def load_hybrid():
    inter = load_npz("interactions.npz").astype(np.float32)
    item_ids = np.load("item_ids.npy")
    # song-to-song similarity from playlists
    S = cosine_similarity(inter.T)
    np.fill_diagonal(S, 0)
    return S, item_ids


S, item_ids = load_hybrid()
row_to_i = {row: i for i, row in enumerate(item_ids)}
warm_mask = np.zeros(len(data), dtype=bool)
warm_mask[item_ids] = True

MODEL = "gemini-3.1-flash-lite"

SYSTEM_PROMPT = """
You convert a music request into target audio features.
Return ONLY a JSON object with exactly these keys and value ranges:

- danceability: float 0 to 1
- energy: float 0 to 1
- loudness: float in dB, typically -19 to -2 (keep it at or below 0)
- speechiness: float 0 to 1 (most songs are below 0.3)
- acousticness: float 0 to 1
- instrumentalness: float 0 to 1 (most songs are near 0)
- liveness: float 0 to 1 (most songs are below 0.3)
- valence: float 0 to 1 (0 = sad, 1 = happy)
- tempo: float in BPM, typically 77 to 175

Use realistic values, not extremes. Example: a workout playlist has high energy,
moderate-to-high danceability, tempo around 130, and loudness around -5.
"""

lo = data[features].min()
hi = data[features].max()


def call_gemini(client, contents, config=None, retries=3):
    for attempt in range(retries):
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config)
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def text_to_features(client, request):
    response = call_gemini(client, request, types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        temperature=0,
    ))
    return json.loads(response.text)


def clean_target(target):
    missing = [f for f in features if f not in target]
    if missing:
        raise ValueError(f"Gemini left out: {missing}")
    return {f: float(np.clip(target[f], lo[f], hi[f])) for f in features}


def recommend_from_features(target, n=10, min_popularity=0):
    row = pd.DataFrame([target])[features]
    vec = scaler.transform(row)
    distances, indices = nn.kneighbors(vec)
    results = data.iloc[indices[0]][["track_name",
                                     "artists", "track_genre", "popularity"]].copy()
    results["distance"] = distances[0]
    results = results[results["popularity"] >= min_popularity]
    return results.head(n)


def recommend_hybrid(liked_rows, n=10, n_cold=3):
    liked_i = [row_to_i[r] for r in liked_rows if r in row_to_i]
    if not liked_i:                       # no playlist data: all slots use audio similarity
        n_cold = n
        warm_rows = np.array([], dtype=int)
    else:
        warm_scores = S[liked_i].sum(axis=0)
        warm_scores[liked_i] = -np.inf
        warm_rows = item_ids[np.argsort(-warm_scores)[: n - n_cold]]

    content = cosine_similarity(Xall[liked_rows], Xall).mean(axis=0)
    if liked_i:
        content[warm_mask] = -np.inf
    content[liked_rows] = -np.inf
    cold_rows = np.argsort(-content)[:n_cold]

    rows = np.concatenate([warm_rows, cold_rows]).astype(int)
    out = data.loc[rows, ["track_name", "artists", "track_genre"]].copy()
    out["source"] = ["playlists"] * \
        len(warm_rows) + ["audio similarity"] * len(cold_rows)
    return out


def explain(client, request, results):
    cols = ["energy", "valence", "tempo", "acousticness"]
    info = data.loc[results.index, ["track_name",
                                    "artists"] + cols].round(2).to_dict("records")
    prompt = f"""User request: {request}
Songs with their audio features: {info}

For each song, write ONE short sentence on why it fits the request.
Use only the audio features given. Describe only what the numbers directly show.
Do not mention lyrics or facts you can't verify.
Return a JSON list of strings, one per song, in the same order.
Vary the wording, and mention a different feature when it is relevant."""
    response = call_gemini(client, prompt, types.GenerateContentConfig(
        response_mime_type="application/json"))
    reasons = json.loads(response.text)
    if len(reasons) != len(results):
        reasons = ["Matches the audio profile of your request."] * len(results)
    return reasons


# ---------- App ----------
st.title("Music Recommender")

api_key = os.environ.get("GEMINI_API_KEY") or st.sidebar.text_input(
    "Gemini API key", type="password")
request = st.text_input("Describe what you want to hear")
min_pop = st.slider("Minimum popularity", 0, 100, 30)

if st.button("Recommend"):
    if not api_key:
        st.warning("Paste your Gemini API key in the sidebar first.")
    elif not request.strip():
        st.warning("Describe what you want to hear first.")
    else:
        client = genai.Client(api_key=api_key)
        try:
            with st.spinner("Finding songs..."):
                target = clean_target(text_to_features(client, request))
                results = recommend_from_features(
                    target, min_popularity=min_pop)
                if not results.empty:
                    results["why"] = explain(client, request, results)

            if results.empty:
                st.info(
                    "No songs matched at this popularity level. Try lowering the slider.")
            else:
                show = results[["track_name", "artists",
                                "track_genre", "why"]].reset_index(drop=True)
                show.index = range(1, len(show) + 1)
                st.table(show)
        except Exception as e:
            st.error(f"Something went wrong: {e}")

st.divider()
st.subheader("Or: start from songs you like")

if "liked" not in st.session_state:
    st.session_state.liked = []

q = st.text_input("Search for a song title")
if q:
    found = data[data["track_name"].str.contains(
        q, case=False, na=False, regex=False)]
    found = found.sort_values("popularity", ascending=False).head(15)
    labels = {i: f"{r.track_name} | {r.artists} | {r.track_genre}" for i,
              r in found.iterrows()}
    if labels:
        pick = st.selectbox("Which one?", list(labels),
                            format_func=lambda i: labels[i])
        if st.button("Add to my songs") and pick not in st.session_state.liked:
            st.session_state.liked.append(pick)
    else:
        st.info("No songs found.")

if st.session_state.liked:
    st.write("Your songs:")
    st.table(data.loc[st.session_state.liked, ["track_name",
             "artists", "track_genre"]].reset_index(drop=True))
    if st.button("Clear my songs"):
        st.session_state.liked = []
        st.rerun()
    if st.button("Recommend from my songs"):
        st.table(recommend_hybrid(st.session_state.liked).reset_index(drop=True))
