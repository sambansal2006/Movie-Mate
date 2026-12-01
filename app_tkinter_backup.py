import tkinter as tk
from tkinter import messagebox
import joblib
import numpy as np
import pandas as pd

artifacts = joblib.load("moviemate_artifacts.joblib")

final_svd = artifacts["final_svd"]
trainset = artifacts["trainset"]
movies_model = artifacts["movies_model"]
tfidf = artifacts["tfidf"]
tfidf_matrix = artifacts["tfidf_matrix"]
cosine_sim = artifacts["cosine_sim"]
popular_movies_train = artifacts["popular_movies_train"]
best_alpha = artifacts["best_alpha"]
movie_id_map = artifacts["movie_id_map"]
train_ratings_model = artifacts["train_ratings_model"]

print("MovieMate models loaded successfully!")

def recommend_hybrid_normalized(user_id, top_n=10, alpha=best_alpha):

    user_inner_id = trainset.to_inner_uid(user_id)
    user_ratings = trainset.ur[user_inner_id]

    rated_movies = set()
    liked_movies = []

    for movie_inner_id, rating in user_ratings:
        movie_id = int(trainset.to_raw_iid(movie_inner_id))
        rated_movies.add(movie_id)

        if rating >= 4.0:
            liked_movies.append((movie_id, rating))

    movie_id_to_index = dict(
        zip(movies_model["movieId"], range(len(movies_model)))
    )

    content_scores = np.zeros(len(movies_model))

    total_weight = sum(rating for _, rating in liked_movies)

    if total_weight > 0:
        for movie_id, rating in liked_movies:

            if movie_id in movie_id_to_index:
                idx = movie_id_to_index[movie_id]

                content_scores += (
                    cosine_sim[idx].toarray().flatten() * rating
                )

        content_scores /= total_weight

    recommendations = []

    for idx, row in movies_model.iterrows():

        movie_id = int(row["movieId"])

        if movie_id in rated_movies:
            continue

        predicted_rating = final_svd.predict(
            user_id, movie_id
        ).est

        cf_score = np.clip(
            (predicted_rating - 0.5) / 4.5,
            0,
            1
        )

        cb_score = content_scores[idx]

        recommendations.append({
            "movieId": movie_id,
            "title": row["title"],
            "genres": row["genres"],
            "predicted_rating": predicted_rating,
            "cf_score": cf_score,
            "cb_score": cb_score
        })

    recommendations = pd.DataFrame(recommendations)

    cf_min = recommendations["cf_score"].min()
    cf_max = recommendations["cf_score"].max()

    cb_min = recommendations["cb_score"].min()
    cb_max = recommendations["cb_score"].max()

    if cf_max > cf_min:
        recommendations["cf_normalized"] = (
            (recommendations["cf_score"] - cf_min) /
            (cf_max - cf_min)
        )
    else:
        recommendations["cf_normalized"] = 0

    if cb_max > cb_min:
        recommendations["cb_normalized"] = (
            (recommendations["cb_score"] - cb_min) /
            (cb_max - cb_min)
        )
    else:
        recommendations["cb_normalized"] = 0

    recommendations["hybrid_score"] = (
        alpha * recommendations["cf_normalized"] +
        (1 - alpha) * recommendations["cb_normalized"]
    )

    recommendations = recommendations.sort_values(
        by="hybrid_score",
        ascending=False
    )

    return recommendations.head(top_n)

def recommend_movies(user_id, top_n=10):

    try:
        trainset.to_inner_uid(user_id)

        recommendations = recommend_hybrid_normalized(
            user_id,
            top_n=top_n
        )

        recommendations["recommendation_type"] = "Personalized Hybrid"

        return recommendations

    except ValueError:

        recommendations = popular_movies_train.head(top_n).copy()

        recommendations["recommendation_type"] = "Popularity Based"

        return recommendations

def get_recommendations():

    user_id = user_entry.get().strip()

    if not user_id.isdigit():
        messagebox.showerror(
            "Invalid Input",
            "Please enter a valid numerical User ID."
        )
        return

    user_id = int(user_id)

    try:
        recommendations = recommend_movies(user_id, top_n=10)

        results_box.delete("1.0", tk.END)

        if recommendations.empty:
            results_box.insert(tk.END, "No recommendations found.")
            return

        recommendation_type = recommendations["recommendation_type"].iloc[0]

        results_box.insert(
            tk.END,
            f"RECOMMENDATION TYPE: {recommendation_type}\n"
        )

        results_box.insert(
            tk.END,
            "=" * 65 + "\n\n"
        )

        for number, (_, row) in enumerate(recommendations.iterrows(), 1):

            results_box.insert(
                tk.END,
                f"{number}. {row['title']}\n"
            )

            results_box.insert(
                tk.END,
                f"   Genres: {row['genres']}\n\n"
            )

            if recommendation_type == "Personalized Hybrid":
                score = row["hybrid_score"]
                results_box.insert(tk.END, f"   Match Score: {score:.3f}\n\n")

            else:
                score = row["popularity_score"]
                results_box.insert(tk.END, f"   Popularity Score: {score:.3f}\n\n")

    except Exception as e:
        messagebox.showerror("Error", f"Something went wrong: {e}")

def recommend_similar_movies():

    movie_name = user_entry.get().strip().lower()

    if not movie_name:
        messagebox.showerror(
            "Invalid Input",
            "Please enter a movie name."
        )
        return

    matches = movies_model[
        movies_model["title"].str.lower().str.contains(
            movie_name, na=False, regex=False
        )
    ]

    if matches.empty:
        messagebox.showinfo("Not Found", "Movie not found.")
        return

    movie_index = matches.index[0]

    similarity_scores = list(
        enumerate(cosine_sim[movie_index].toarray().flatten())
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = [
        item for item in similarity_scores
        if item[0] != movie_index
    ][:10]

    results_box.config(state="normal")
    results_box.delete("1.0", tk.END)

    results_box.insert(
        tk.END,
        f"MOVIES SIMILAR TO: {matches.iloc[0]['title']}\n\n"
    )

    for number, (index, score) in enumerate(similarity_scores, 1):

        movie = movies_model.iloc[index]

        results_box.insert(
            tk.END,
            f"{number}. {movie['title']}\n"
        )

        results_box.insert(
            tk.END,
            f"   Genres: {movie['genres']}\n"
        )

        results_box.insert(
            tk.END,
            f"   Genre Similarity: {score:.3f}\n\n"
        )

    results_box.config(state="disabled")

def search_movie():

    movie_name = search_entry.get().strip().lower()

    if not movie_name:
        messagebox.showerror("Invalid Input", "Please enter a movie name.")
        return

    results_box.delete("1.0", tk.END)

    results_box.config(state="normal")

    matches = movies_model[
        movies_model["title"].str.lower().str.contains(
            movie_name, na=False, regex=False
        )
    ]

    if matches.empty:
        results_box.insert(tk.END, "No movies found.")
        return

    results_box.insert(tk.END, "MOVIE SEARCH RESULTS\n\n")

    for number, (_, row) in enumerate(matches.head(10).iterrows(), 1):

        results_box.insert(
            tk.END,
            f"{number}. {row['title']}\n"
        )

        results_box.insert(
            tk.END,
            f"   Genres: {row['genres']}\n\n"
        )

    results_box.config(state="disabled")

def show_movie_details():

    movie_name = search_entry.get().strip().lower()

    if not movie_name:
        messagebox.showerror("Invalid Input", "Please enter a movie name.")
        return

    matches = movies_model[
        movies_model["title"].str.lower().str.contains(
            movie_name, na=False, regex=False
        )
    ]

    if matches.empty:
        messagebox.showinfo("Not Found", "No matching movie found.")
        return

    movie = matches.iloc[0]

    details = (
        f"Movie ID: {movie['movieId']}\n\n"
        f"Title: {movie['title']}\n\n"
        f"Genres: {movie['genres']}"
    )

    messagebox.showinfo("Movie Details", details)

root = tk.Tk()

root.title("MovieMate - Movie Recommendation System")
root.geometry("800x600")
root.configure(bg="#1e1e2e")

heading = tk.Label(
    root,
    text="MovieMate",
    font=("Arial", 28, "bold"),
    bg="#1e1e2e",
    fg="white"
)
heading.pack(pady=30)

subtitle = tk.Label(
    root,
    text="Your Personal Movie Recommendation System",
    font=("Arial", 13),
    bg="#1e1e2e",
    fg="lightgray"
)
subtitle.pack()

instructions = tk.Label(
    root,
    text="Enter a movie you like and discover similar movies!",
    font=("Arial", 11),
    bg="#1e1e2e",
    fg="lightgray"
)

instructions.pack(pady=15)

score_info = tk.Label(
    root,
    text="Higher similarity scores indicate closer genre matches.",
    font=("Arial", 9),
    bg="#1e1e2e",
    fg="lightgray"
)

score_info.pack(pady=3)

user_label = tk.Label(
    root,
    text="Enter a Movie Name:",
    font=("Arial", 12),
    bg="#1e1e2e",
    fg="white"
)

user_label.pack(pady=(40, 10))

user_entry = tk.Entry(
    root,
    font=("Arial", 12),
    width=30
)

user_entry.pack()

user_entry.bind(
    "<Return>",
    lambda event: recommend_similar_movies()
)

recommend_button = tk.Button(
    root,
    text="Recommend Similar Movies",
    font=("Arial", 12, "bold"),
    bg="#6c63ff",
    fg="white",
    width=25,
    cursor="hand2",
    command=recommend_similar_movies
)

recommend_button.pack(pady=20)

search_label = tk.Label(
    root,
    text="Search Movie:",
    font=("Arial", 12),
    bg="#1e1e2e",
    fg="white"
)

search_label.pack(pady=(20, 10))

search_entry = tk.Entry(
    root,
    font=("Arial", 12),
    width=25
)

search_entry.pack()

search_entry.bind(
    "<Return>",
    lambda event: search_movie()
)

search_button = tk.Button(
    root,
    text="Search Movie",
    font=("Arial", 11, "bold"),
    bg="#44445a",
    fg="white",
    width=20,
    cursor="hand2",
    command=search_movie
)

search_button.pack(pady=5)

details_button = tk.Button(
    root,
    text="Show Movie Details",
    font=("Arial", 11, "bold"),
    bg="#6c63ff",
    fg="white",
    width=20,
    cursor="hand2",
    command=show_movie_details
)

details_button.pack(pady=5)

clear_button = tk.Button(
    root,
    text="Clear Results",
    font=("Arial", 10),
    bg="#44445a",
    fg="white",
    width=15,
    cursor="hand2",
    command=lambda: (
        results_box.config(state="normal"),
        results_box.delete("1.0", tk.END),
        results_box.config(state="disabled")
    )
)

clear_button.pack(pady=5)

results_heading = tk.Label(
    root,
    text="Similar Movie Results",
    font=("Arial", 16, "bold"),
    bg="#1e1e2e",
    fg="white"
)

results_heading.pack(pady=(15, 5))

results_frame = tk.Frame(root, bg="#1e1e2e")
results_frame.pack(pady=10)

results_box = tk.Text(
    results_frame,
    height=15,
    width=75,
    bg="#252538",
    fg="white"
)

scrollbar = tk.Scrollbar(
    results_frame,
    command=results_box.yview
)

results_box.config(yscrollcommand=scrollbar.set)

results_box.pack(side="left")
scrollbar.pack(side="right", fill="y")

results_box.pack(pady=15)

results_box.insert(
    tk.END,
    "Your movie recommendations will appear here.\n\n"
    "Start by entering a movie name above!"
)

results_box.config(state="disabled")

root.mainloop()

