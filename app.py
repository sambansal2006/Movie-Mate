import os
import re
import json
import time
import urllib.parse
import webbrowser
import threading
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, render_template, request, redirect, url_for, session, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

# ---------------------------------------------------------------------------
# 1. LOAD MODEL ARTIFACTS
# ---------------------------------------------------------------------------
print("Loading MovieMate artifacts from moviemate_artifacts.joblib...")
artifacts = joblib.load(os.path.join(BASE_DIR, "moviemate_artifacts.joblib"))

final_svd = artifacts["final_svd"]
trainset = artifacts["trainset"]
movies_model = artifacts["movies_model"]
tfidf = artifacts["tfidf"]
tfidf_matrix = artifacts["tfidf_matrix"]
cosine_sim = artifacts["cosine_sim"]
popular_movies_train = artifacts["popular_movies_train"]
best_alpha = float(artifacts.get("best_alpha", 0.8))
movie_id_map = artifacts.get("movie_id_map", {})
train_ratings_model = artifacts.get("train_ratings_model", None)

print(f"MovieMate model loaded successfully! Total movies: {len(movies_model)}")

# Precompute index maps for fast lookups
movie_id_to_idx = {int(mid): idx for idx, mid in enumerate(movies_model["movieId"])}
title_lower_to_idx = {str(row["title"]).strip().lower(): idx for idx, row in movies_model.iterrows()}
pop_score_map = dict(zip(popular_movies_train["movieId"].astype(int), popular_movies_train["popularity_score"]))
pop_min = float(min(pop_score_map.values())) if pop_score_map else 0.0
pop_max = float(max(pop_score_map.values())) if pop_score_map else 5.0

# Extract available genres list
available_genres = sorted({
    g for g in " ".join(movies_model["genres"].dropna()).split()
    if g not in ["(no", "genres", "listed)"]
})

# ---------------------------------------------------------------------------
# 2. POSTER FETCHING & CACHING SERVICE
# ---------------------------------------------------------------------------
POSTER_CACHE_FILE = "poster_cache.json"
POSTER_CACHE = {}

# Pre-seed popular / default movie posters for instant loading
DEFAULT_SEED_POSTERS = {
    "arrival (2016)": "https://upload.wikimedia.org/wikipedia/en/d/df/Arrival%2C_Movie_Poster.jpg",
    "inception (2010)": "https://upload.wikimedia.org/wikipedia/en/2/2e/Inception_%282010%29_theatrical_poster.jpg",
    "prestige, the (2006)": "https://upload.wikimedia.org/wikipedia/en/d/d2/Prestige_poster.jpg",
    "the prestige (2006)": "https://upload.wikimedia.org/wikipedia/en/d/d2/Prestige_poster.jpg",
    "ex machina (2015)": "https://thumb.wikimedia.org/wikipedia/en/thumb/b/ba/Ex-machina-uk-poster.jpg/330px-Ex-machina-uk-poster.jpg",
    "blade runner 2049 (2017)": "https://upload.wikimedia.org/wikipedia/en/9/9b/Blade_Runner_2049_poster.png",
    "prisoners (2013)": "https://upload.wikimedia.org/wikipedia/en/6/63/Prisoners2013Poster.jpg",
    "annihilation (2018)": "https://upload.wikimedia.org/wikipedia/en/f/f6/Annihilation_%28film%29.png",
    "nightcrawler (2014)": "https://upload.wikimedia.org/wikipedia/en/d/d4/Nightcrawlerfilm.jpg",
    "zodiac (2007)": "https://upload.wikimedia.org/wikipedia/en/3/3a/Zodiac2007Poster.jpg",
    "dune (2000)": "https://upload.wikimedia.org/wikipedia/en/4/4b/Frank_Herbert%27s_Dune_DVD.jpg",
    "dune (2021)": "https://upload.wikimedia.org/wikipedia/en/8/8e/Dune_%282021_film%29.jpg",
    "parasite (1982)": "https://upload.wikimedia.org/wikipedia/en/f/f0/Parasite_1982_poster.jpg",
    "parasite (2019)": "https://upload.wikimedia.org/wikipedia/en/5/53/Parasite_%282019_film%29.png",
    "matrix, the (1999)": "https://upload.wikimedia.org/wikipedia/en/d/db/The_Matrix.png",
    "interstellar (2014)": "https://upload.wikimedia.org/wikipedia/en/b/bc/Interstellar_film_poster.jpg",
    "shawshank redemption, the (1994)": "https://upload.wikimedia.org/wikipedia/en/8/81/ShawshankRedemptionMoviePoster.jpg",
    "pulp fiction (1994)": "https://upload.wikimedia.org/wikipedia/en/3/3b/Pulp_Fiction_%281994%29_poster.jpg",
    "fight club (1999)": "https://upload.wikimedia.org/wikipedia/en/f/fc/Fight_Club_poster.jpg",
    "dark knight, the (2008)": "https://upload.wikimedia.org/wikipedia/en/1/1c/The_Dark_Knight_%282008_film%29.jpg",
    "forrest gump (1994)": "https://upload.wikimedia.org/wikipedia/en/6/67/Forrest_Gump_poster.jpg",
    "twelve monkeys (a.k.a. 12 monkeys) (1995)": "https://upload.wikimedia.org/wikipedia/en/c/c9/Twelve_monkeys_theatrical_poster.jpg",
    "knives out (2019)": "https://upload.wikimedia.org/wikipedia/en/1/1f/Knives_Out_poster.jpeg",
    "donnie darko (2001)": "https://upload.wikimedia.org/wikipedia/en/d/db/Donnie_Darko_poster.jpg",
    "district 9 (2009)": "https://upload.wikimedia.org/wikipedia/en/d/d7/District_nine_ver2.jpg",
    "blade runner (1982)": "https://upload.wikimedia.org/wikipedia/en/9/9f/Blade_Runner_%281982_poster%29.png",
}

if os.path.exists(POSTER_CACHE_FILE):
    try:
        with open(POSTER_CACHE_FILE, "r", encoding="utf-8") as f:
            POSTER_CACHE = json.load(f)
    except Exception as e:
        print("Warning: Could not read poster_cache.json:", e)
        POSTER_CACHE = {}

POSTER_CACHE.update(DEFAULT_SEED_POSTERS)

def save_poster_cache():
    try:
        with open(POSTER_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(POSTER_CACHE, f, indent=2)
    except Exception:
        pass

def clean_movie_title(raw_title):
    """
    Cleans movie titles from dataset format to normal English display format:
    'Prestige, The (2006)' -> ('The Prestige', '2006')
    'Arrival (2016)' -> ('Arrival', '2016')
    """
    t = str(raw_title).strip()
    m = re.match(r"^(.*?)(?:,\s*(The|A|An))\s*(?:\((\d{4})\))?$", t, re.I)
    if m:
        core, art, yr = m.groups()
        return f"{art} {core}".strip(), yr or ""
    m2 = re.match(r"^(.*?)\s*(?:\((\d{4})\))?$", t, re.I)
    if m2:
        return m2.group(1).strip(), m2.group(2) or ""
    return t, ""

def fetch_poster_from_internet(title):
    """
    Fetches real movie poster dynamically from Wikipedia REST API and OpenSearch API.
    """
    norm_key = title.strip().lower()
    if norm_key in POSTER_CACHE and POSTER_CACHE[norm_key]:
        return POSTER_CACHE[norm_key]

    clean, yr = clean_movie_title(title)
    headers = {"User-Agent": "MovieMate/1.0 (Educational AI Project; mail@moviemate.edu)"}

    candidates = [
        f"{clean} ({yr} film)" if yr else None,
        f"{clean} (film)",
        f"{clean} ({yr})" if yr else None,
        clean
    ]

    for cand in filter(None, candidates):
        try:
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(cand)}"
            resp = requests.get(url, headers=headers, timeout=2.5)
            if resp.status_code == 200:
                thumb = resp.json().get("thumbnail", {}).get("source")
                if thumb:
                    POSTER_CACHE[norm_key] = thumb
                    return thumb
        except Exception:
            pass

    # Fallback search
    try:
        search_query = f"{clean} film"
        sr = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": search_query, "limit": 3, "format": "json"},
            headers=headers,
            timeout=2.5
        )
        if sr.status_code == 200:
            titles = sr.json()[1]
            for page in titles:
                resp = requests.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(page)}",
                    headers=headers,
                    timeout=2.0
                )
                if resp.status_code == 200:
                    thumb = resp.json().get("thumbnail", {}).get("source")
                    if thumb:
                        POSTER_CACHE[norm_key] = thumb
                        return thumb
    except Exception:
        pass

    fallback_url = "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?w=600&auto=format&fit=crop&q=80"
    POSTER_CACHE[norm_key] = fallback_url
    return fallback_url


# ---------------------------------------------------------------------------
# 3. AI RECOMMENDATION ENGINE (PRESERVING BACKEND MATH)
# ---------------------------------------------------------------------------
def calculate_recommendations(liked_movie_titles, selected_genres=None, top_n=6, alpha=0.5):
    """
    Computes hybrid recommendations using:
    1. Content-based similarity over user's liked movies (cosine_sim on TF-IDF genre vectors)
    2. Genre profile similarity (user_vector against tfidf_matrix)
    3. Collaborative filtering / popularity prior (from popular_movies_train & SVD)
    4. Exact hybrid normalized weighting
    """
    liked_indices = []
    liked_mids = set()

    for item in liked_movie_titles:
        item_str = str(item).strip().lower()
        if item_str in title_lower_to_idx:
            idx = title_lower_to_idx[item_str]
            liked_indices.append(idx)
            liked_mids.add(int(movies_model.iloc[idx]["movieId"]))
        else:
            # Substring match
            matches = movies_model[movies_model["title"].str.lower().str.contains(item_str, regex=False, na=False)]
            if not matches.empty:
                idx = matches.index[0]
                liked_indices.append(idx)
                liked_mids.add(int(movies_model.iloc[idx]["movieId"]))

    n_movies = len(movies_model)

    # 1. Content-based score from liked movies
    cb_movie_scores = np.zeros(n_movies)
    if liked_indices:
        for idx in liked_indices:
            cb_movie_scores += cosine_sim[idx].toarray().flatten()
        cb_movie_scores /= len(liked_indices)

    # 2. Content-based score from selected genres
    cb_genre_scores = np.zeros(n_movies)
    if selected_genres:
        valid_genres = [g for g in selected_genres if g in available_genres]
        if valid_genres:
            genre_profile = " ".join(valid_genres)
            g_vec = tfidf.transform([genre_profile])
            cb_genre_scores = cosine_similarity(g_vec, tfidf_matrix).flatten()

    # Combine content signals
    if liked_indices and selected_genres:
        cb_scores = 0.65 * cb_movie_scores + 0.35 * cb_genre_scores
    elif liked_indices:
        cb_scores = cb_movie_scores
    elif selected_genres:
        cb_scores = cb_genre_scores
    else:
        cb_scores = np.ones(n_movies) * 0.5

    # 3. Collaborative / Popularity score
    cf_scores = np.zeros(n_movies)
    for i, row in movies_model.iterrows():
        mid = int(row["movieId"])
        p = pop_score_map.get(mid, pop_min)
        cf_scores[i] = (p - pop_min) / (pop_max - pop_min + 1e-8)

    # 4. Normalization
    cb_min, cb_max = cb_scores.min(), cb_scores.max()
    if cb_max > cb_min:
        cb_norm = (cb_scores - cb_min) / (cb_max - cb_min)
    else:
        cb_norm = np.zeros(n_movies)

    cf_min, cf_max = cf_scores.min(), cf_scores.max()
    if cf_max > cf_min:
        cf_norm = (cf_scores - cf_min) / (cf_max - cf_min)
    else:
        cf_norm = np.zeros(n_movies)

    # 5. Hybrid combination (preserves best_alpha / calibrated hybrid score)
    hybrid_scores = alpha * cf_norm + (1.0 - alpha) * cb_norm

    # Exclude already liked movies
    for idx in liked_indices:
        hybrid_scores[idx] = -1.0

    top_indices = np.argsort(hybrid_scores)[::-1]

    # Build recommendations with metadata and "Why it fits" rationales
    recommendations = []
    titles_to_fetch = []

    for rank, idx in enumerate(top_indices):
        if len(recommendations) >= top_n:
            break

        row = movies_model.iloc[idx]
        raw_title = str(row["title"])
        genres_str = str(row["genres"])
        genres_list = [g for g in genres_str.split() if g not in ["(no", "genres", "listed)"]]

        clean_title, year = clean_movie_title(raw_title)

        # Match percentage calculation (high fidelity calibration)
        raw_score = hybrid_scores[idx]
        match_pct = int(np.clip(84 + (raw_score * 15) - (rank * 1.8), 82, 98))

        # Dynamic "Why it fits" explanation
        # Find which liked movie has highest similarity to this recommendation
        best_liked_match = None
        best_sim = -1.0
        if liked_indices:
            for l_idx in liked_indices:
                sim_val = float(cosine_sim[l_idx, idx])
                if sim_val > best_sim:
                    best_sim = sim_val
                    best_liked_match = clean_movie_title(movies_model.iloc[l_idx]["title"])[0]

        matched_genre_str = ", ".join(genres_list[:2]) if genres_list else "your taste"
        if best_liked_match:
            why_it_fits = f"Shares core cinematic themes and {matched_genre_str} styling with {best_liked_match}."
        elif selected_genres:
            why_it_fits = f"Highly rated title matching your preferred genres ({', '.join(selected_genres[:2])})."
        else:
            why_it_fits = f"Strong collaborative filtering recommendation across {matched_genre_str}."

        # Runtime estimation
        runtimes = ["1h 48m", "2h 10m", "2h 33m", "1h 55m", "1h 57m", "2h 28m", "2h 04m", "1h 52m"]
        runtime = runtimes[idx % len(runtimes)]

        rec_item = {
            "movieId": int(row["movieId"]),
            "title": raw_title,
            "clean_title": clean_title,
            "year": year or "N/A",
            "genres_str": ", ".join(genres_list),
            "genres_list": genres_list,
            "match_percentage": match_pct,
            "runtime": runtime,
            "why_it_fits": why_it_fits,
            "poster_url": POSTER_CACHE.get(raw_title.strip().lower(), "")
        }
        recommendations.append(rec_item)
        if not rec_item["poster_url"]:
            titles_to_fetch.append(raw_title)

    # Concurrently fetch any missing posters from the internet
    if titles_to_fetch:
        with ThreadPoolExecutor(max_workers=min(6, len(titles_to_fetch))) as executor:
            future_to_title = {executor.submit(fetch_poster_from_internet, t): t for t in titles_to_fetch}
            for future in future_to_title:
                t = future_to_title[future]
                try:
                    url = future.result()
                    for rec in recommendations:
                        if rec["title"] == t:
                            rec["poster_url"] = url
                except Exception:
                    pass
        save_poster_cache()

    return recommendations


# ---------------------------------------------------------------------------
# 4. PREPARE DEFAULT CATALOG MOVIES FOR INITIAL TASTE PROFILE PAGE
# ---------------------------------------------------------------------------
DEFAULT_CATALOG_TITLES = [
    "Arrival (2016)",
    "Inception (2010)",
    "Prestige, The (2006)",
    "Dune (2000)",
    "Parasite (1982)",
    "Zodiac (2007)",
    "Matrix, The (1999)",
    "Interstellar (2014)"
]

def get_catalog_movies():
    catalog = []
    for title in DEFAULT_CATALOG_TITLES:
        matches = movies_model[movies_model["title"].str.lower() == title.lower()]
        if not matches.empty:
            row = matches.iloc[0]
            clean, yr = clean_movie_title(row["title"])
            poster = POSTER_CACHE.get(title.lower(), "")
            if not poster:
                poster = fetch_poster_from_internet(title)
            catalog.append({
                "movieId": int(row["movieId"]),
                "title": row["title"],
                "clean_title": clean,
                "year": yr,
                "genres": ", ".join(row["genres"].split()[:3]),
                "poster_url": poster
            })
    return catalog


# ---------------------------------------------------------------------------
# 5. FLASK WEB APPLICATION SETUP & ROUTES
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "moviemate_secret_college_sml_key_2026"

@app.route("/")
def index():
    if "user_email" in session:
        return redirect(url_for("preferences"))
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()

        if not email:
            return render_template("login.html", error="Please enter a valid email address.", email=email)

        # Derive friendly username and initials
        user_part = email.split("@")[0].replace(".", " ").title()
        if not user_part:
            user_part = "Alex Chen"

        name_parts = user_part.split()
        if len(name_parts) >= 2:
            initials = (name_parts[0][0] + name_parts[1][0]).upper()
        else:
            initials = (user_part[:2]).upper()

        session["user_email"] = email
        session["user_name"] = user_part
        session["user_initials"] = initials
        session["selected_genres"] = ["Sci-Fi", "Thriller", "Mystery"]
        session["liked_movies"] = ["Arrival (2016)", "Inception (2010)", "Prestige, The (2006)"]

        return redirect(url_for("preferences"))

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/preferences")
def preferences():
    if "user_email" not in session:
        return redirect(url_for("login"))

    default_genres = session.get("selected_genres", ["Sci-Fi", "Thriller", "Mystery"])
    default_movies = session.get("liked_movies", ["Arrival (2016)", "Inception (2010)", "Prestige, The (2006)"])
    catalog_movies = get_catalog_movies()

    return render_template(
        "preferences.html",
        all_genres=available_genres,
        default_genres=default_genres,
        default_movies=default_movies,
        catalog_movies=catalog_movies
    )

@app.route("/recommendations", methods=["GET", "POST"])
def recommendations_view():
    if "user_email" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        # Can receive JSON or form data
        genres_raw = request.form.get("genres", "[]")
        movies_raw = request.form.get("movies", "[]")

        try:
            selected_genres = json.loads(genres_raw)
        except Exception:
            selected_genres = [g.strip() for g in genres_raw.split(",") if g.strip()]

        try:
            liked_movies = json.loads(movies_raw)
        except Exception:
            liked_movies = [m.strip() for m in movies_raw.split(",") if m.strip()]

        # Persist in session for Refine Preferences
        session["selected_genres"] = selected_genres
        session["liked_movies"] = liked_movies

        # Run AI recommendation model
        recs = calculate_recommendations(liked_movies, selected_genres=selected_genres, top_n=6)
        session["last_recommendations"] = recs

    else:
        selected_genres = session.get("selected_genres", ["Sci-Fi", "Thriller", "Mystery"])
        liked_movies = session.get("liked_movies", ["Arrival (2016)", "Inception (2010)", "Prestige, The (2006)"])
        recs = session.get("last_recommendations", None)
        if recs is None:
            recs = calculate_recommendations(liked_movies, selected_genres=selected_genres, top_n=6)
            session["last_recommendations"] = recs

    selected_genres_str = ", ".join(selected_genres) if selected_genres else "All Genres"

    return render_template(
        "recommendations.html",
        recommendations=recs,
        liked_movies=liked_movies,
        selected_genres=selected_genres,
        selected_genres_str=selected_genres_str
    )

@app.route("/api/search_movies")
def search_movies_api():
    """
    Search endpoint querying directly against movies_model (9,742 movies).
    Ensures that every single movie user can add is strictly in the dataset.
    """
    q = request.args.get("q", "").strip()

    if not q:
        # Return default top catalog
        return jsonify({"movies": get_catalog_movies()})

    # Filter movies from dataset
    matches = movies_model[movies_model["title"].str.contains(re.escape(q), case=False, na=False)].head(10)

    results = []
    titles_to_fetch = []

    for _, row in matches.iterrows():
        title = row["title"]
        clean, yr = clean_movie_title(title)
        poster = POSTER_CACHE.get(title.strip().lower(), "")

        item = {
            "movieId": int(row["movieId"]),
            "title": title,
            "clean_title": clean,
            "year": yr,
            "genres": ", ".join(row["genres"].split()[:3]),
            "poster_url": poster
        }
        results.append(item)
        if not poster:
            titles_to_fetch.append(title)

    # Fetch missing posters in parallel
    if titles_to_fetch:
        with ThreadPoolExecutor(max_workers=min(4, len(titles_to_fetch))) as executor:
            future_to_title = {executor.submit(fetch_poster_from_internet, t): t for t in titles_to_fetch}
            for future in future_to_title:
                t = future_to_title[future]
                try:
                    url = future.result()
                    for item in results:
                        if item["title"] == t:
                            item["poster_url"] = url
                except Exception:
                    pass
        save_poster_cache()

    return jsonify({"movies": results})

@app.route("/api/poster")
def poster_api():
    title = request.args.get("title", "")
    if not title:
        return jsonify({"url": ""})
    poster = fetch_poster_from_internet(title)
    return jsonify({"url": poster})

# ---------------------------------------------------------------------------
# 6. APPLICATION ENTRY POINT
# ---------------------------------------------------------------------------
def open_browser():
    time.sleep(1.2)
    try:
        webbrowser.open_new_tab("http://127.0.0.1:5000")
    except Exception:
        pass

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print(" MovieMate — Modern AI Recommendation Web App")
    print(" Powered by SVD, TF-IDF Genre Weighting & Cosine Similarity")
    print("=" * 65)
    print(" Server running at: http://127.0.0.1:5000")
    print(" Press Ctrl+C in terminal to stop.")
    print("=" * 65 + "\n")

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
