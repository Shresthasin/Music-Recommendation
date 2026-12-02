# Music Recommender
Music Recommender is a recommendation system app that helps you find songs based on your preferences, mood or liked music. It differs from other recommendation system as it uses a LLM to understand your mood and suggest songs based on that. Songs you like are recommended with a routed hybrid: collaborative filtering where playlist data exists, audio similarity where it doesn't.

## How it works
**Data and cleaning** (Spotify Tracks Dataset from Kaggle, by maharshipandya)
1. Dropped the leftover index column and rows with missing names
2. Removed repeated tracks (same `track_id`), then removed the same recording listed under different IDs or artist spellings by deduping on cleaned title + main artist
3. Removed 162 tracks where tempo or time signature was 0 (failed audio analysis)
4. Result: 77,375 unique tracks

**Describe-what-you-want mode**
1. The audio features are scaled with `StandardScaler`, so no single feature dominates the distance
2. Gemini converts the request into target values for 9 audio features, with realistic ranges given in the prompt
3. Each value is clipped to the range seen in the data, so a bad LLM answer can't break the search
4. Nearest-neighbor search with cosine distance finds the closest songs
5. Gemini explains each pick using only the audio numbers it was given, and I spot-checked a sample of explanations

**Songs-I-like mode (routed hybrid)**
- Songs that appear in playlist data are recommended with **item-item collaborative filtering**
- Songs with no playlist data are recommended by **audio similarity**
- Each result is labeled with its source (`playlists` or `audio similarity`)

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

- The Gemini API key goes in the sidebar of the app (or set `GEMINI_API_KEY`). It's only needed for text requests.
- `clean_tracks.csv`, `interactions.npz`, and `item_ids.npy` must be in the same folder.
- The app uses about 700 MB of memory for the song similarity matrix.

## Results

### Content-based (audio features)
Tested on 5,000 randomly chosen songs, measuring how often a song's 10 nearest neighbors share its genre label.

| Model               | Genre match |
|---------------------|-------------|
| Content-based       |    11.2%    |
| Random              |    0.97%    |
| Popularity baseline |    0.51%    |

About 11x better than random. This is a proxy metric: genre labels are noisy and similar-sounding songs often have different tags.

### Collaborative filtering and hybrid
Playlist data: 2,255 users, 13,223 matched songs, 193,958 interactions, 99.35% sparse. Each user's songs were split 80/20, and models were scored on recovering the hidden 20%.

| Model                             | Precision@10 | Recall@10 |
|-----------------------------------|--------------|-----------|
| Popularity                        |     3.5%     |    2.5%   |
| Content-based (audio)             |     0.6%     |    0.5%   |
| Item-item collaborative filtering |     14.3%    |    13.6%  |

Cold-start test (10% of songs hidden from the playlist data entirely, 2,070 users):

| Model         | Precision@10 | Recall@10 |
|---------------|--------------|-----------|
| Random        |     0.64%    |   0.95%   |
| Content-based |     2.34%    |   3.11%   |

Random is a stand-in for item-item, which has no data on these songs

Findings:
- A weighted blend of item-item and audio scores did not beat item-item on songs that have playlist data, so the hybrid is **routed by song** instead
- Scoring cold songs by average similarity to a user's songs scored slightly higher than scoring by the single closest song (2.34% vs 1.92% precision@10). The difference is small.


## Limitations

- Only 17% of tracks (13,223 of 77,375) have playlist data, matched on cleaned title and artist, so some real matches are missed
- Playlist data covers the first 2 million rows of the file and is treated as playlist co-occurrence, not listening history. Playlist co-occurrence likely reflects "same artist" grouping (for example, an Elton John query returned mostly Elton John songs), so some of item-item's accuracy may be artist loyalty rather than taste.
- Audio features capture how a song sounds, not language, culture, or genre, and genre tags in the dataset are noisy
- About 10% of songs have popularity 0 (little recent listening, not necessarily bad songs), so the popularity slider can hide good obscure tracks
- `energy` and `loudness` overlap, but removing `loudness` lowered the score on a 1,000-song test.
- Vague text requests get middle-of-the-road interpretations
- The routed hybrid has been tested in two parts (warm songs and cold songs) but not as a single end-to-end model
- Cold-start scores are low in absolute terms. The win is relative to random
- The describe-what-you-want mode was judged by inspecting results for several requests, not measured quantitatively.

## Data sources

- Spotify Tracks Dataset (Kaggle, maharshipandya)
- Spotify Playlists Dataset (Zenodo, University of Innsbruck), used only in notebook 02. It isn't in this repo because of its size, so download it separately to re-run that notebook.

## Reproducing the data files

- `clean_tracks.csv` comes from the Kaggle dataset (cleaning steps in `01_content_based.ipynb`)
- `interactions.npz` and `item_ids.npy` come from the Zenodo playlist dataset. Point `02_collaborative_hybrid.ipynb` at `spotify_dataset.csv` (it reads the first 2 million rows, and the file path is specific to my machine) and run it.

## Next steps

- Cap results per artist so the warm half has more variety
- Evaluate the routed hybrid end to end
- Load more playlist rows to cover more tracks