"""Preprocess the TMDB 5000 dataset and build recommendation artifacts.

The pipeline intentionally keeps feature extraction, NLP cleaning, vectorization,
evaluation, and graph generation in one executable module so a reviewer can
trace the full machine learning workflow from raw CSV files to deployed model
files.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.stem.porter import PorterStemmer
    from nltk.tokenize import RegexpTokenizer
except ImportError:  # pragma: no cover - requirements.txt installs nltk.
    nltk_stopwords = None
    PorterStemmer = None
    RegexpTokenizer = None


ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
MODEL_DIR = ROOT_DIR / "model"
REPORTS_DIR = ROOT_DIR / "reports"
DEFAULT_MOVIES_CSV = DATASET_DIR / "tmdb_5000_movies.csv"
DEFAULT_CREDITS_CSV = DATASET_DIR / "tmdb_5000_credits.csv"

LOGGER = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class ModelArtifacts:
    movies: pd.DataFrame
    similarity: np.ndarray
    vectorizer: CountVectorizer
    metrics: dict[str, Any]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def _load_stop_words() -> set[str]:
    """Load NLTK stop words with a no-network fallback."""
    if nltk_stopwords is not None:
        try:
            return set(nltk_stopwords.words("english"))
        except LookupError:
            LOGGER.warning(
                "NLTK stopwords corpus not found. Falling back to sklearn stop words. "
                "Run `python -m nltk.downloader stopwords` for the full NLTK corpus."
            )
    return set(ENGLISH_STOP_WORDS)


STOP_WORDS = _load_stop_words()
STEMMER = PorterStemmer() if PorterStemmer else None
TOKENIZER = RegexpTokenizer(r"[A-Za-z0-9]+") if RegexpTokenizer else None


def safe_literal_eval(value: Any) -> list[dict[str, Any]]:
    """Parse TMDB JSON-like strings safely into Python objects."""
    if isinstance(value, list):
        return value
    if pd.isna(value) or value == "":
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []


def compact_phrase(value: Any) -> str:
    """Convert a multi-word entity into a single recommendation token."""
    if value is None or pd.isna(value):
        return ""
    words = TOKEN_PATTERN.findall(str(value))
    return "".join(words)


def extract_names(value: Any, limit: int | None = None) -> list[str]:
    records = safe_literal_eval(value)
    names = [compact_phrase(item.get("name", "")) for item in records if isinstance(item, dict)]
    names = [name for name in names if name]
    return names[:limit] if limit else names


def extract_director(value: Any) -> str:
    for item in safe_literal_eval(value):
        if isinstance(item, dict) and item.get("job") == "Director":
            return compact_phrase(item.get("name", ""))
    return ""


def tokenize(text: str) -> list[str]:
    if TOKENIZER is not None:
        return TOKENIZER.tokenize(text)
    return TOKEN_PATTERN.findall(text)


def normalize_tags(text: str) -> str:
    """Lowercase, tokenize, remove stop words, and stem tags."""
    tokens = []
    for token in tokenize(text.lower()):
        if token in STOP_WORDS or len(token) <= 1:
            continue
        tokens.append(STEMMER.stem(token) if STEMMER else token)
    return " ".join(tokens)


def ensure_columns(frame: pd.DataFrame, defaults: dict[str, Any]) -> pd.DataFrame:
    frame = frame.copy()
    for column, default in defaults.items():
        if column not in frame.columns:
            frame[column] = default
    return frame


def read_tmdb_csvs(
    movies_csv: Path = DEFAULT_MOVIES_CSV,
    credits_csv: Path = DEFAULT_CREDITS_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not movies_csv.exists() or not credits_csv.exists():
        missing = [str(path) for path in (movies_csv, credits_csv) if not path.exists()]
        raise FileNotFoundError(
            "Missing TMDB dataset file(s): "
            + ", ".join(missing)
            + ". Place the Kaggle TMDB 5000 CSV files in the dataset folder or run with --sample."
        )
    return pd.read_csv(movies_csv), pd.read_csv(credits_csv)


def prepare_movie_dataset(movies_raw: pd.DataFrame, credits_raw: pd.DataFrame) -> pd.DataFrame:
    """Merge, clean, and feature-engineer the movie dataset."""
    required_movies = {"title", "genres", "keywords", "overview"}
    required_credits = {"title", "cast", "crew"}
    missing_movies = required_movies - set(movies_raw.columns)
    missing_credits = required_credits - set(credits_raw.columns)
    if missing_movies or missing_credits:
        raise ValueError(
            "Dataset columns are incomplete. "
            f"Missing movie columns: {sorted(missing_movies)}; "
            f"missing credit columns: {sorted(missing_credits)}"
        )

    movies = movies_raw.copy()
    credits = credits_raw.copy()
    if "id" in movies.columns:
        movies = movies.rename(columns={"id": "tmdb_id"})
    if "movie_id" in credits.columns:
        credits = credits.rename(columns={"movie_id": "credit_movie_id"})

    data = movies.merge(credits, on="title", how="inner", suffixes=("", "_credits"))
    data = data.drop_duplicates(subset=["title"]).reset_index(drop=True)
    data = ensure_columns(
        data,
        {
            "tmdb_id": data.get("credit_movie_id", pd.Series(dtype="Int64")),
            "release_date": "",
            "vote_average": np.nan,
            "vote_count": np.nan,
            "popularity": np.nan,
        },
    )

    data["overview"] = data["overview"].fillna("")
    data["genres"] = data["genres"].apply(extract_names)
    data["keywords"] = data["keywords"].apply(extract_names)
    data["cast"] = data["cast"].apply(lambda value: extract_names(value, limit=3))
    data["director"] = data["crew"].apply(extract_director)
    data["release_date"] = data["release_date"].fillna("")
    data["vote_average"] = pd.to_numeric(data["vote_average"], errors="coerce")
    data["vote_count"] = pd.to_numeric(data["vote_count"], errors="coerce")
    data["popularity"] = pd.to_numeric(data["popularity"], errors="coerce")

    def build_tags(row: pd.Series) -> str:
        entities: list[str] = []
        entities.extend(row["genres"])
        entities.extend(row["keywords"])
        entities.extend(row["cast"])
        if row["director"]:
            entities.append(row["director"])
        entities.append(row["overview"])
        return normalize_tags(" ".join(entities))

    data["tags"] = data.apply(build_tags, axis=1)
    data = data[data["tags"].str.len() > 0].reset_index(drop=True)

    selected_columns = [
        "tmdb_id",
        "title",
        "overview",
        "genres",
        "keywords",
        "cast",
        "director",
        "tags",
        "release_date",
        "vote_average",
        "vote_count",
        "popularity",
    ]
    return data[selected_columns]


def build_similarity_model(
    movies: pd.DataFrame,
    max_features: int = 5000,
) -> tuple[np.ndarray, CountVectorizer]:
    vectorizer = CountVectorizer(max_features=max_features, stop_words="english")
    vectors = vectorizer.fit_transform(movies["tags"])
    similarity = cosine_similarity(vectors).astype(np.float32)
    return similarity, vectorizer


def recommend_indices(similarity: np.ndarray, movie_index: int, k: int = 10) -> list[int]:
    sorted_indices = np.argsort(similarity[movie_index])[::-1]
    return [int(index) for index in sorted_indices if index != movie_index][:k]


def evaluate_recommender(
    movies: pd.DataFrame,
    similarity: np.ndarray,
    k: int = 10,
    reports_dir: Path | None = REPORTS_DIR,
    generate_graphs: bool = True,
) -> dict[str, Any]:
    """Compute offline metrics using genre overlap as an interpretable proxy label."""
    if len(movies) == 0:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "coverage": 0.0,
            "evaluated_movies": 0,
            "k": k,
        }

    genre_sets = [set(genres) for genres in movies["genres"]]
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    covered_recommendations: set[int] = set()
    recommendation_counter: Counter[int] = Counter()

    for index, genres in enumerate(genre_sets):
        if not genres:
            continue
        relevant = {
            candidate
            for candidate, candidate_genres in enumerate(genre_sets)
            if candidate != index and genres.intersection(candidate_genres)
        }
        if not relevant:
            continue
        recommendations = recommend_indices(similarity, index, k=k)
        recommendation_counter.update(recommendations)
        covered_recommendations.update(recommendations)
        relevant_hits = len(set(recommendations).intersection(relevant))
        precision_scores.append(relevant_hits / max(k, 1))
        recall_scores.append(relevant_hits / len(relevant))

    metrics = {
        "precision_at_k": round(float(np.mean(precision_scores)), 4) if precision_scores else 0.0,
        "recall_at_k": round(float(np.mean(recall_scores)), 4) if recall_scores else 0.0,
        "coverage": round(len(covered_recommendations) / len(movies), 4),
        "evaluated_movies": len(precision_scores),
        "k": k,
        "total_movies": int(len(movies)),
    }

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "evaluation_metrics.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )
        if generate_graphs:
            figures_dir = reports_dir / "figures"
            figures_dir.mkdir(exist_ok=True)
            plot_similarity_distribution(similarity, figures_dir / "similarity_distribution.png")
            plot_genre_distribution(movies, figures_dir / "genre_distribution.png")
            plot_top_recommended_movies(
                movies,
                recommendation_counter,
                figures_dir / "top_recommended_movies.png",
            )

    return metrics


def plot_similarity_distribution(similarity: np.ndarray, output_path: Path) -> None:
    upper_triangle = similarity[np.triu_indices_from(similarity, k=1)]
    if upper_triangle.size > 500_000:
        rng = np.random.default_rng(42)
        upper_triangle = rng.choice(upper_triangle, size=500_000, replace=False)

    plt.figure(figsize=(9, 5))
    sns.histplot(upper_triangle, bins=40, color="#24736f")
    plt.title("Cosine Similarity Distribution")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Movie pairs")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_genre_distribution(movies: pd.DataFrame, output_path: Path) -> None:
    genre_counter = Counter(genre for genres in movies["genres"] for genre in genres)
    top_genres = genre_counter.most_common(15)
    labels = [name for name, _ in top_genres]
    values = [count for _, count in top_genres]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=values, y=labels, color="#5c7cfa")
    plt.title("Top Movie Genres")
    plt.xlabel("Number of movies")
    plt.ylabel("Genre")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_top_recommended_movies(
    movies: pd.DataFrame,
    recommendation_counter: Counter[int],
    output_path: Path,
) -> None:
    top_movies = recommendation_counter.most_common(15)
    labels = [str(movies.iloc[index]["title"]) for index, _ in top_movies]
    values = [count for _, count in top_movies]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=values, y=labels, color="#d8912c")
    plt.title("Most Frequently Recommended Movies")
    plt.xlabel("Recommendation count")
    plt.ylabel("Movie")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_artifacts(
    movies: pd.DataFrame,
    similarity: np.ndarray,
    vectorizer: CountVectorizer,
    metrics: dict[str, Any],
    model_dir: Path = MODEL_DIR,
    sample: bool = False,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(movies, model_dir / "movies.pkl", compress=3)
    joblib.dump(similarity, model_dir / "similarity.pkl", compress=3)
    joblib.dump(vectorizer, model_dir / "vectorizer.pkl", compress=3)
    metadata = {
        "sample_model": sample,
        "movie_count": int(len(movies)),
        "feature_count": int(len(vectorizer.get_feature_names_out())),
        "metrics": metrics,
    }
    (model_dir / "model_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def build_artifacts(
    movies_raw: pd.DataFrame,
    credits_raw: pd.DataFrame,
    model_dir: Path = MODEL_DIR,
    reports_dir: Path = REPORTS_DIR,
    sample: bool = False,
    generate_graphs: bool = True,
) -> ModelArtifacts:
    movies = prepare_movie_dataset(movies_raw, credits_raw)
    similarity, vectorizer = build_similarity_model(movies)
    metrics = evaluate_recommender(
        movies,
        similarity,
        reports_dir=reports_dir,
        generate_graphs=generate_graphs,
    )
    save_artifacts(movies, similarity, vectorizer, metrics, model_dir=model_dir, sample=sample)
    return ModelArtifacts(movies=movies, similarity=similarity, vectorizer=vectorizer, metrics=metrics)


def _json_list(names: Iterable[str]) -> str:
    return str([{"id": index + 1, "name": name} for index, name in enumerate(names)])


def _crew_json(director: str) -> str:
    return str(
        [
            {"job": "Director", "name": director},
            {"job": "Producer", "name": "Sample Producer"},
        ]
    )


def _cast_json(names: Iterable[str]) -> str:
    return str([{"cast_id": index + 1, "name": name} for index, name in enumerate(names)])


def load_sample_dataframes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small TMDB-shaped dataset for local smoke tests when Kaggle files are absent."""
    rows = [
        {
            "id": 19995,
            "title": "Avatar",
            "overview": "A marine on an alien moon joins a native civilization and protects their world.",
            "genres": _json_list(["Action", "Adventure", "Science Fiction"]),
            "keywords": _json_list(["alien", "planet", "marine", "future"]),
            "release_date": "2009-12-18",
            "vote_average": 7.6,
            "vote_count": 12800,
            "popularity": 150.4,
        },
        {
            "id": 118340,
            "title": "Guardians of the Galaxy",
            "overview": "A band of interstellar outlaws protects the galaxy from a powerful villain.",
            "genres": _json_list(["Action", "Adventure", "Science Fiction"]),
            "keywords": _json_list(["space", "galaxy", "team", "outlaw"]),
            "release_date": "2014-08-01",
            "vote_average": 7.9,
            "vote_count": 9800,
            "popularity": 95.1,
        },
        {
            "id": 49529,
            "title": "John Carter",
            "overview": "A former soldier is transported to Mars and becomes part of a planetary conflict.",
            "genres": _json_list(["Action", "Adventure", "Science Fiction"]),
            "keywords": _json_list(["mars", "soldier", "planet", "alien"]),
            "release_date": "2012-03-09",
            "vote_average": 6.3,
            "vote_count": 4200,
            "popularity": 62.7,
        },
        {
            "id": 13475,
            "title": "Star Trek",
            "overview": "A young crew aboard a starship faces a dangerous enemy from the future.",
            "genres": _json_list(["Action", "Adventure", "Science Fiction"]),
            "keywords": _json_list(["space", "starship", "future", "crew"]),
            "release_date": "2009-05-08",
            "vote_average": 7.4,
            "vote_count": 6100,
            "popularity": 85.2,
        },
        {
            "id": 157336,
            "title": "Interstellar",
            "overview": "Explorers travel through a wormhole to find a new home for humanity.",
            "genres": _json_list(["Adventure", "Drama", "Science Fiction"]),
            "keywords": _json_list(["space", "wormhole", "future", "time"]),
            "release_date": "2014-11-07",
            "vote_average": 8.4,
            "vote_count": 12500,
            "popularity": 120.8,
        },
        {
            "id": 680,
            "title": "Pulp Fiction",
            "overview": "Intertwined crime stories unfold across Los Angeles with sharp dialogue.",
            "genres": _json_list(["Crime", "Drama"]),
            "keywords": _json_list(["crime", "los angeles", "gangster", "dialogue"]),
            "release_date": "1994-10-14",
            "vote_average": 8.5,
            "vote_count": 11000,
            "popularity": 88.5,
        },
        {
            "id": 27205,
            "title": "Inception",
            "overview": "A thief enters dreams to steal secrets and plants an idea in a target mind.",
            "genres": _json_list(["Action", "Science Fiction", "Thriller"]),
            "keywords": _json_list(["dream", "thief", "mind", "heist"]),
            "release_date": "2010-07-16",
            "vote_average": 8.3,
            "vote_count": 14000,
            "popularity": 132.9,
        },
        {
            "id": 155,
            "title": "The Dark Knight",
            "overview": "A masked hero faces a chaotic criminal who tests the soul of a city.",
            "genres": _json_list(["Action", "Crime", "Drama"]),
            "keywords": _json_list(["hero", "city", "villain", "crime"]),
            "release_date": "2008-07-18",
            "vote_average": 8.5,
            "vote_count": 13000,
            "popularity": 122.2,
        },
        {
            "id": 603,
            "title": "The Matrix",
            "overview": "A hacker discovers a simulated reality and joins a rebellion.",
            "genres": _json_list(["Action", "Science Fiction"]),
            "keywords": _json_list(["simulation", "hacker", "future", "rebellion"]),
            "release_date": "1999-03-31",
            "vote_average": 8.2,
            "vote_count": 10000,
            "popularity": 105.0,
        },
        {
            "id": 862,
            "title": "Toy Story",
            "overview": "A group of toys comes alive when humans are not around.",
            "genres": _json_list(["Animation", "Comedy", "Family"]),
            "keywords": _json_list(["toy", "friendship", "child", "adventure"]),
            "release_date": "1995-11-22",
            "vote_average": 7.9,
            "vote_count": 9000,
            "popularity": 70.2,
        },
        {
            "id": 12,
            "title": "Finding Nemo",
            "overview": "A timid father crosses the ocean to find his missing son.",
            "genres": _json_list(["Animation", "Family", "Adventure"]),
            "keywords": _json_list(["ocean", "family", "search", "fish"]),
            "release_date": "2003-05-30",
            "vote_average": 7.8,
            "vote_count": 8700,
            "popularity": 68.5,
        },
        {
            "id": 24428,
            "title": "The Avengers",
            "overview": "Superheroes assemble to stop a powerful enemy from conquering Earth.",
            "genres": _json_list(["Action", "Adventure", "Science Fiction"]),
            "keywords": _json_list(["superhero", "team", "earth", "invasion"]),
            "release_date": "2012-05-04",
            "vote_average": 7.7,
            "vote_count": 11800,
            "popularity": 115.7,
        },
    ]
    credit_rows = [
        ("Avatar", 19995, ["Sam Worthington", "Zoe Saldana", "Sigourney Weaver"], "James Cameron"),
        ("Guardians of the Galaxy", 118340, ["Chris Pratt", "Zoe Saldana", "Dave Bautista"], "James Gunn"),
        ("John Carter", 49529, ["Taylor Kitsch", "Lynn Collins", "Willem Dafoe"], "Andrew Stanton"),
        ("Star Trek", 13475, ["Chris Pine", "Zachary Quinto", "Zoe Saldana"], "J. J. Abrams"),
        ("Interstellar", 157336, ["Matthew McConaughey", "Anne Hathaway", "Jessica Chastain"], "Christopher Nolan"),
        ("Pulp Fiction", 680, ["John Travolta", "Uma Thurman", "Samuel L. Jackson"], "Quentin Tarantino"),
        ("Inception", 27205, ["Leonardo DiCaprio", "Joseph Gordon-Levitt", "Elliot Page"], "Christopher Nolan"),
        ("The Dark Knight", 155, ["Christian Bale", "Heath Ledger", "Aaron Eckhart"], "Christopher Nolan"),
        ("The Matrix", 603, ["Keanu Reeves", "Laurence Fishburne", "Carrie-Anne Moss"], "Lana Wachowski"),
        ("Toy Story", 862, ["Tom Hanks", "Tim Allen", "Don Rickles"], "John Lasseter"),
        ("Finding Nemo", 12, ["Albert Brooks", "Ellen DeGeneres", "Alexander Gould"], "Andrew Stanton"),
        ("The Avengers", 24428, ["Robert Downey Jr.", "Chris Evans", "Scarlett Johansson"], "Joss Whedon"),
    ]
    credits = [
        {
            "movie_id": movie_id,
            "title": title,
            "cast": _cast_json(cast),
            "crew": _crew_json(director),
        }
        for title, movie_id, cast, director in credit_rows
    ]
    return pd.DataFrame(rows), pd.DataFrame(credits)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TMDB movie recommendation artifacts.")
    parser.add_argument("--movies", type=Path, default=DEFAULT_MOVIES_CSV, help="Path to tmdb_5000_movies.csv")
    parser.add_argument("--credits", type=Path, default=DEFAULT_CREDITS_CSV, help="Path to tmdb_5000_credits.csv")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="Output directory for .pkl files")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Output directory for metrics and graphs")
    parser.add_argument("--sample", action="store_true", help="Build a small demo model without the Kaggle CSV files")
    parser.add_argument("--skip-graphs", action="store_true", help="Skip matplotlib/seaborn graph generation")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = parse_args(argv)
    try:
        if args.sample:
            LOGGER.info("Building sample model artifacts.")
            movies_raw, credits_raw = load_sample_dataframes()
        else:
            LOGGER.info("Reading TMDB CSV files.")
            movies_raw, credits_raw = read_tmdb_csvs(args.movies, args.credits)

        artifacts = build_artifacts(
            movies_raw,
            credits_raw,
            model_dir=args.model_dir,
            reports_dir=args.reports_dir,
            sample=args.sample,
            generate_graphs=not args.skip_graphs,
        )
    except Exception as exc:  # pragma: no cover - CLI guard.
        LOGGER.error("%s", exc)
        return 1

    LOGGER.info("Saved %s movies to %s", len(artifacts.movies), args.model_dir / "movies.pkl")
    LOGGER.info("Precision@%s: %.4f", artifacts.metrics["k"], artifacts.metrics["precision_at_k"])
    LOGGER.info("Recall@%s: %.4f", artifacts.metrics["k"], artifacts.metrics["recall_at_k"])
    LOGGER.info("Coverage: %.4f", artifacts.metrics["coverage"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
