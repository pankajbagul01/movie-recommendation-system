# Movie Recommendation System Project Report

## 1. Problem Statement

Users often need fast discovery of movies that share themes, genres, actors, or
creative direction with a movie they already like. The objective is to build a
content-based recommendation system that ranks similar movies using metadata and
natural language processing.

## 2. Literature Review

Recommendation systems are commonly grouped into collaborative filtering,
content-based filtering, and hybrid methods. Collaborative filtering relies on
user-item interactions, while content-based filtering uses item attributes. This
project chooses content-based filtering because the TMDB 5000 dataset provides
rich movie metadata but not explicit user behavior.

## 3. Dataset Description

The project uses the TMDB 5000 Movies Dataset:

- `tmdb_5000_movies.csv`: movie metadata such as title, genres, keywords,
  overview, release date, rating, vote count, and popularity.
- `tmdb_5000_credits.csv`: cast and crew details, including actors and director.

The datasets are merged on `title`.

## 4. Data Preprocessing

Preprocessing includes:

- Loading both CSV files with Pandas.
- Removing duplicates by movie title.
- Handling missing overviews and numeric metadata.
- Safely parsing JSON-like strings with `ast.literal_eval`.
- Extracting genre names, keyword names, top 3 actors, and director.

## 5. Feature Engineering

The engineered `tags` feature combines:

- Genres
- Keywords
- Top 3 cast members
- Director
- Overview

Text processing includes lowercase conversion, tokenization, stop-word removal,
and Porter stemming through NLTK.

## 6. Recommendation Algorithm

The model uses content-based filtering:

1. `CountVectorizer(max_features=5000, stop_words="english")` converts tags into
   vectors.
2. `cosine_similarity()` computes pairwise similarity.
3. `recommend(movie_name)` fuzzy-matches the selected title, sorts similarity
   scores in descending order, and returns the top 10 movies.

## 7. Evaluation Metrics

Because the dataset has no explicit user relevance labels, genre overlap is used
as an interpretable proxy for offline evaluation.

- Precision@K: share of top K recommendations sharing at least one genre.
- Recall@K: share of relevant same-genre movies retrieved in top K.
- Coverage: share of catalog items that appear in any top K recommendation list.

Generated metrics are saved to:

- `reports/evaluation_metrics.json`

## 8. Results

After running preprocessing, generated visualizations are saved here:

- `reports/figures/similarity_distribution.png`
- `reports/figures/genre_distribution.png`
- `reports/figures/top_recommended_movies.png`

These graphs support interpretation of similarity spread, dataset genre balance,
and recommendation popularity concentration.

## 9. Screenshots

Recommended screenshots for the final submission:

- Home page with autocomplete and trending movies.
- Recommendation page for `Avatar`.
- Analytics dashboard with charts.
- About page explaining the ML pipeline.

Save screenshots in `reports/screenshots/` before publishing the repository.

## 10. Conclusion

The project demonstrates a complete machine learning workflow from raw metadata
to deployed Flask application. It uses NLP preprocessing, feature engineering,
cosine similarity, cached external metadata, analytics visualizations, and
model persistence with Joblib.

## 11. Future Scope

- Add collaborative filtering when user-rating data is available.
- Build a hybrid recommender that combines content and popularity priors.
- Use sentence embeddings for richer semantic similarity.
- Add Docker deployment and CI checks.
- Track anonymous interaction feedback for online evaluation.
