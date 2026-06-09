# Movie Recommendation System using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Content--Based--Filtering-24736f?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-GitHub--Ready-d8912c?style=for-the-badge)

A complete end-to-end **content-based movie recommendation system** built with
Python, machine learning, NLP preprocessing, Flask, TMDB API integration, and a
responsive web interface.

This project was designed as a portfolio-ready machine learning application for
a Computer Engineering student applying to programs such as **Amazon ML Summer
School**. It demonstrates practical ML engineering: raw dataset processing,
feature engineering, model persistence, recommendation ranking, evaluation,
dashboard analytics, API integration, and deployment-ready Flask structure.

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Demo Workflow](#demo-workflow)
- [Screenshots](#screenshots)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Recommendation Algorithm](#recommendation-algorithm)
- [Evaluation Metrics](#evaluation-metrics)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Run the Application](#run-the-application)
- [TMDB API Setup](#tmdb-api-setup)
- [Testing](#testing)
- [Deployment Notes](#deployment-notes)
- [Results](#results)
- [What This Project Demonstrates](#what-this-project-demonstrates)
- [Future Improvements](#future-improvements)

## Project Overview

The system recommends movies similar to a selected movie by analyzing content
metadata from the **TMDB 5000 Movies Dataset**.

It uses:

- Movie genres
- Keywords
- Top 3 cast members
- Director
- Movie overview

These fields are combined into a single NLP feature called `tags`, transformed
into vectors using `CountVectorizer`, and compared using cosine similarity.

Example:

```text
Input: Avatar

Top recommendations:
1. John Carter
2. Star Trek
3. Guardians of the Galaxy
4. The Matrix
5. Interstellar
```

## Key Features

- Content-based movie recommendation engine
- NLP preprocessing with tokenization, stop-word removal, and Porter stemming
- Feature engineering from structured and unstructured movie metadata
- Cosine similarity based ranking
- Fuzzy movie search and typo correction
- Autocomplete search bar
- Recently searched movies
- TMDB API integration for posters, ratings, release dates, and popularity
- Local API response caching for faster performance
- Dark and light mode
- Responsive Flask web application
- Recommendation confidence score
- Analytics dashboard with genre, actor, director, rating, and popularity charts
- Offline evaluation with Precision@K, Recall@K, and coverage
- Joblib model persistence
- Unit tests for preprocessing and recommendation behavior

## Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python 3.11+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | NLTK, Porter Stemmer |
| Model Persistence | Joblib |
| Backend | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Visualization | Matplotlib, Seaborn, Canvas charts |
| API | TMDB API |
| Testing | unittest |

## Demo Workflow

1. User searches for a movie.
2. The app applies fuzzy matching if the title has a typo.
3. The recommendation engine finds the selected movie vector.
4. Cosine similarity scores are sorted in descending order.
5. The top 10 most similar movies are displayed.
6. TMDB metadata is fetched or loaded from cache.
7. The UI shows posters, ratings, genres, release dates, and confidence scores.

## Screenshots

Add screenshots in `reports/screenshots/` before publishing your GitHub
repository.

Recommended screenshot files:

| Page | Suggested File |
| --- | --- |
| Home page with search and trending movies | `reports/screenshots/home.png` |
| Recommendation results page | `reports/screenshots/recommendations.png` |
| Analytics dashboard | `reports/screenshots/analytics.png` |
| About / ML pipeline page | `reports/screenshots/about.png` |

You can embed them like this after adding the images:

```markdown
![Home Page](reports/screenshots/home.png)
![Recommendations](reports/screenshots/recommendations.png)
![Analytics Dashboard](reports/screenshots/analytics.png)
```

## Machine Learning Pipeline

```text
Raw TMDB CSV files
        |
        v
Load movies and credits datasets
        |
        v
Merge on movie title
        |
        v
Parse JSON-like columns
        |
        v
Extract genres, keywords, cast, and director
        |
        v
Create combined tags feature
        |
        v
Lowercase + tokenize + remove stop words + stem
        |
        v
Vectorize with CountVectorizer
        |
        v
Compute cosine similarity matrix
        |
        v
Save movies.pkl and similarity.pkl
        |
        v
Serve recommendations through Flask
```

## Recommendation Algorithm

This project uses **content-based filtering**.

Each movie is represented by a text profile:

```text
genres + keywords + top cast + director + overview
```

The cleaned text is vectorized using:

```python
CountVectorizer(max_features=5000, stop_words="english")
```

Similarity is calculated using:

```python
cosine_similarity(vectors)
```

The `recommend(movie_name)` function:

1. Accepts a movie title.
2. Corrects spelling mistakes using fuzzy matching.
3. Finds the movie index.
4. Retrieves similarity scores from the similarity matrix.
5. Sorts scores in descending order.
6. Returns the top 10 recommendations with similarity and confidence scores.

## Evaluation Metrics

The dataset does not include explicit user feedback, so this project uses genre
overlap as an interpretable offline relevance proxy.

Implemented metrics:

- **Precision@K**: how many recommended movies share relevant genres
- **Recall@K**: how many relevant movies are retrieved in the top K
- **Recommendation Coverage**: how much of the catalog appears in recommendation lists

Generated report files:

```text
reports/evaluation_metrics.json
reports/figures/similarity_distribution.png
reports/figures/genre_distribution.png
reports/figures/top_recommended_movies.png
```

Current sample-model metrics:

| Metric | Value |
| --- | ---: |
| Precision@10 | 0.7417 |
| Recall@10 | 0.9917 |
| Coverage | 1.0000 |

These sample metrics are generated from the built-in demo dataset. After adding
the full TMDB 5000 CSV files, run preprocessing again to generate full-dataset
metrics.

## Project Structure

```text
movie-recommendation-system/
+-- app.py
+-- wsgi.py
+-- recommendation_engine.py
+-- preprocessing.py
+-- tmdb_client.py
+-- requirements.txt
+-- Procfile
+-- runtime.txt
+-- LICENSE
+-- README.md
+-- .env.example
+-- .github/
|   +-- workflows/
|       +-- ci.yml
+-- dataset/
|   +-- README.md
|   +-- tmdb_5000_movies.csv
|   +-- tmdb_5000_credits.csv
+-- model/
|   +-- movies.pkl
|   +-- similarity.pkl
|   +-- vectorizer.pkl
|   +-- model_info.json
+-- templates/
|   +-- index.html
|   +-- recommendations.html
|   +-- analytics.html
|   +-- about.html
|   +-- base.html
+-- static/
|   +-- css/
|   +-- js/
|   +-- images/
+-- notebooks/
+-- reports/
|   +-- project_report.md
|   +-- evaluation_metrics.json
|   +-- figures/
|   +-- screenshots/
+-- tests/
    +-- test_recommendation_pipeline.py
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/movie-recommendation-system.git
cd movie-recommendation-system
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download NLTK stop words:

```bash
python -m nltk.downloader stopwords
```

## Dataset Setup

Download the **TMDB 5000 Movies Dataset** and place both CSV files inside the
`dataset/` folder:

```text
dataset/tmdb_5000_movies.csv
dataset/tmdb_5000_credits.csv
```

Build the recommendation artifacts:

```bash
python preprocessing.py
```

This creates:

```text
model/movies.pkl
model/similarity.pkl
model/vectorizer.pkl
model/model_info.json
```

For a quick local demo without the Kaggle dataset:

```bash
python preprocessing.py --sample
```

## Run the Application

Start the Flask server:

```bash
python app.py
```

Open the app:

```text
http://127.0.0.1:5000
```

Health check:

```text
http://127.0.0.1:5000/health
```

## TMDB API Setup

The app works without a TMDB API key by using local metadata and a placeholder
poster. To enable dynamic posters and richer metadata, create a `.env` file:

```bash
copy .env.example .env
```

Then add your key:

```text
TMDB_API_KEY=your_tmdb_api_key_here
```

TMDB responses are cached in:

```text
model/tmdb_cache.json
```

This keeps the UI faster and avoids unnecessary repeated API requests.

## Testing

Run the unit tests:

```bash
python -m unittest discover -s tests
```

Compile-check the main Python files:

```bash
python -m compileall app.py preprocessing.py recommendation_engine.py tmdb_client.py
```

## Deployment Notes

The repository includes deployment-friendly entry points:

```text
wsgi.py
Procfile
runtime.txt
```

For platforms such as Render or Railway, use:

```bash
gunicorn wsgi:app
```

The app also includes a GitHub Actions workflow at
`.github/workflows/ci.yml`. On every push or pull request to `main`, it installs
dependencies, builds the sample model, runs tests, and compile-checks the main
Python files.

## Results

Sample recommendation for `Avatar`:

| Rank | Movie | Similarity Score |
| ---: | --- | ---: |
| 1 | John Carter | 0.2798 |
| 2 | Star Trek | 0.2502 |
| 3 | Guardians of the Galaxy | 0.2331 |
| 4 | The Matrix | 0.1865 |
| 5 | Interstellar | 0.1435 |

Generated visual reports:

![Genre Distribution](reports/figures/genre_distribution.png)
![Similarity Distribution](reports/figures/similarity_distribution.png)
![Top Recommended Movies](reports/figures/top_recommended_movies.png)

## What This Project Demonstrates

This project is suitable for a resume or GitHub portfolio because it shows:

- End-to-end machine learning project development
- Real-world dataset preprocessing
- NLP-based feature engineering
- Recommendation system design
- Similarity search with cosine similarity
- Model serialization and reuse
- Flask backend development
- API integration and caching
- Responsive frontend implementation
- Data visualization and analytics
- Testing and clean project structure

## Future Improvements

- Add collaborative filtering using user ratings.
- Combine content similarity with popularity-based ranking.
- Use TF-IDF or sentence embeddings for richer semantic matching.
- Add Docker support for deployment.
- Deploy on Render, Railway, or AWS.
- Add CI checks with GitHub Actions.
- Add feedback tracking for online recommendation evaluation.

## GitHub Upload Checklist

- Keep `.env`, `.venv`, `__pycache__`, and local logs out of GitHub.
- Do not upload the raw Kaggle CSV files unless the dataset license allows it.
- Add screenshots to `reports/screenshots/`.
- Regenerate model artifacts with the full dataset before final submission.
- Update the repository URL in the clone command after creating your GitHub repo.
