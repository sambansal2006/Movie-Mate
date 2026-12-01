# MovieMate 🎬

A modern AI-powered movie recommendation system built as a College Statistical Machine Learning (SML) project. It combines **Collaborative Filtering (SVD)** and **Content-Based Filtering (TF-IDF & Cosine Similarity)** into a normalized hybrid recommendation engine with a sleek web UI.

---

## 🌟 Key Features

- **Modern Web Interface**: Responsive Tailwind CSS UI featuring Outfit & Hanken Grotesk typography and Material Symbols icons.
- **Authentication Flow**: User sign-in interface with email and password.
- **Interactive Taste Profile**:
  - Filter by favorite genres (`Sci-Fi`, `Thriller`, `Mystery`, `Action`, `Drama`, etc.) with live selection counts.
  - Search and select liked movies directly from the 9,742-film dataset (`movies_model`).
  - Active selection tray with one-click removal.
- **Recommendations Dashboard**:
  - Ranked recommendations based on SML similarity and Bayesian popularity.
  - Live movie posters fetched dynamically from the Wikipedia REST API with local caching.
  - Calibrated SML Match percentage badges (e.g. `96% Match`), "Top Pick" tags, runtime info, and "Why it fits" rationales.
  - Interactive movie bookmarking and "Refine Preferences" workflow.

---

## 🏗️ Architecture & Model Pipeline

1. **Collaborative Filtering**: Matrix factorization using **Surprise SVD** trained on user ratings.
2. **Content-Based Filtering**:
   - Genre vectors transformed with **TF-IDF Vectorizer**.
   - Pairwise **Cosine Similarity** matrix computed across all 9,742 movies.
3. **Hybrid Normalization**:
   $$Score = \alpha \cdot CF_{norm} + (1 - \alpha) \cdot CB_{norm}$$
   where $\alpha = 0.8$ prioritizes proven user affinity while incorporating content features.

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/MovieMate.git
cd MovieMate
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Model Artifacts
Make sure `moviemate_artifacts.joblib` is placed in the project root directory.
*(If you downloaded this project from GitHub, download `moviemate_artifacts.joblib` from the repository's Releases or project drive link and place it in the root folder).*

### 4. Run the Application
```bash
python app.py
```
Or on Windows, simply double-click `run.bat`.

The application will launch and automatically open at **`http://127.0.0.1:5000`**.

---

## 📁 Project Structure

```text
Movie Mate/
├── app.py                      # Main Flask application & recommendation engine
├── MovieMate.ipynb             # SML model training & evaluation notebook
├── moviemate_artifacts.joblib  # Trained model artifacts & matrices
├── poster_cache.json           # Cached poster URLs for offline/fast load
├── run.bat                     # Windows one-click launcher
├── requirements.txt            # Python dependencies
├── templates/                  # Jinja2 HTML templates
│   ├── login.html              # Authentication page
│   ├── preferences.html        # Taste profile & movie selection
│   └── recommendations.html    # Recommendations display with posters
└── app_tkinter_backup.py       # Original Tkinter desktop UI backup
```
