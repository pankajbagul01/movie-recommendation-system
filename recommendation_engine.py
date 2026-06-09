"""Content-based recommendation engine for the Flask application."""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
TITLE_PATTERN = re.compile(r"[^a-z0-9]+")


class ModelNotFoundError(RuntimeError):
    """Raised when preprocessing artifacts have not been generated yet."""


class MovieNotFoundError(ValueError):
    def __init__(self, query: str, suggestions: list[str]):
        super().__init__(f"Movie not found: {query}")
        self.query = query
        self.suggestions = suggestions


@dataclass(frozen=True)
class MatchResult:
    index: int
    title: str
    score: float
    was_corrected: bool


def normalize_title(title: str) -> str:
    return TITLE_PATTERN.sub(" ", title.lower()).strip()


def _clean_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _row_to_dict(row: pd.Series) -> dict[str, Any]:
    payload = {column: _clean_value(row[column]) for column in row.index}
    payload["genres_display"] = ", ".join(payload.get("genres") or [])
    payload["cast_display"] = ", ".join(payload.get("cast") or [])
    payload["rating"] = payload.get("vote_average")
    return payload


class MovieRecommender:
    def __init__(self, model_dir: Path = MODEL_DIR) -> None:
        self.model_dir = model_dir
        movies_path = model_dir / "movies.pkl"
        similarity_path = model_dir / "similarity.pkl"
        if not movies_path.exists() or not similarity_path.exists():
            raise ModelNotFoundError(
                "Model files are missing. Run `python preprocessing.py` after placing the TMDB CSV files "
                "in dataset/, or run `python preprocessing.py --sample` for a demo model."
            )

        self.movies: pd.DataFrame = joblib.load(movies_path)
        self.similarity: np.ndarray = joblib.load(similarity_path)
        self.metadata = self._load_metadata()
        self.titles = self.movies["title"].astype(str).tolist()
        self.normalized_titles = [normalize_title(title) for title in self.titles]
        self.title_to_index = {title: index for index, title in enumerate(self.normalized_titles)}

    def _load_metadata(self) -> dict[str, Any]:
        path = self.model_dir / "model_info.json"
        if not path.exists():
            return {"sample_model": False, "movie_count": len(self.movies)}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"sample_model": False, "movie_count": len(self.movies)}

    @property
    def is_sample_model(self) -> bool:
        return bool(self.metadata.get("sample_model"))

    def find_movie(self, query: str) -> MatchResult:
        cleaned_query = normalize_title(query)
        if not cleaned_query:
            raise MovieNotFoundError(query, self.suggest_movies(query))

        if cleaned_query in self.title_to_index:
            index = self.title_to_index[cleaned_query]
            return MatchResult(index=index, title=self.titles[index], score=1.0, was_corrected=False)

        for index, normalized in enumerate(self.normalized_titles):
            if cleaned_query in normalized or normalized in cleaned_query:
                score = difflib.SequenceMatcher(None, cleaned_query, normalized).ratio()
                return MatchResult(index=index, title=self.titles[index], score=score, was_corrected=True)

        candidates = difflib.get_close_matches(cleaned_query, self.normalized_titles, n=1, cutoff=0.55)
        if candidates:
            index = self.title_to_index[candidates[0]]
            score = difflib.SequenceMatcher(None, cleaned_query, candidates[0]).ratio()
            return MatchResult(index=index, title=self.titles[index], score=score, was_corrected=True)

        raise MovieNotFoundError(query, self.suggest_movies(query))

    def recommend(self, movie_name: str, top_n: int = 10) -> dict[str, Any]:
        match = self.find_movie(movie_name)
        scores = list(enumerate(self.similarity[match.index]))
        ranked = sorted(scores, key=lambda item: item[1], reverse=True)
        recommendations = []

        for index, score in ranked:
            if index == match.index:
                continue
            row = _row_to_dict(self.movies.iloc[index])
            row["similarity_score"] = round(float(score), 4)
            row["confidence_score"] = round(float(score) * 100, 1)
            recommendations.append(row)
            if len(recommendations) >= top_n:
                break

        selected = _row_to_dict(self.movies.iloc[match.index])
        selected["match_score"] = round(match.score, 3)
        selected["was_corrected"] = match.was_corrected
        selected["requested_title"] = movie_name
        selected["matched_title"] = match.title
        return {"selected": selected, "recommendations": recommendations}

    def suggest_movies(self, query: str, limit: int = 8) -> list[str]:
        cleaned_query = normalize_title(query)
        if not cleaned_query:
            return self.trending_titles(limit)

        prefix_matches = [
            self.titles[index]
            for index, normalized in enumerate(self.normalized_titles)
            if normalized.startswith(cleaned_query)
        ]
        contains_matches = [
            self.titles[index]
            for index, normalized in enumerate(self.normalized_titles)
            if cleaned_query in normalized and self.titles[index] not in prefix_matches
        ]
        fuzzy_matches = [
            self.titles[self.title_to_index[match]]
            for match in difflib.get_close_matches(cleaned_query, self.normalized_titles, n=limit, cutoff=0.45)
        ]
        combined = []
        for title in [*prefix_matches, *contains_matches, *fuzzy_matches]:
            if title not in combined:
                combined.append(title)
            if len(combined) >= limit:
                break
        return combined

    def trending_titles(self, limit: int = 10) -> list[str]:
        return [movie["title"] for movie in self.trending_movies(limit)]

    def trending_movies(self, limit: int = 10) -> list[dict[str, Any]]:
        frame = self.movies.copy()
        for column in ("popularity", "vote_average", "vote_count"):
            frame[column] = pd.to_numeric(frame.get(column), errors="coerce").fillna(0)
        frame = frame.sort_values(
            by=["popularity", "vote_average", "vote_count"],
            ascending=[False, False, False],
        )
        return [_row_to_dict(row) for _, row in frame.head(limit).iterrows()]

    def analytics(self) -> dict[str, Any]:
        genre_counter = self._counter_from_list_column("genres")
        actor_counter = self._counter_from_list_column("cast")
        director_counter = Counter(
            director for director in self.movies["director"].fillna("").astype(str) if director
        )
        ratings = pd.to_numeric(self.movies["vote_average"], errors="coerce").dropna()
        popularity = pd.to_numeric(self.movies["popularity"], errors="coerce").dropna()

        return {
            "total_movies": int(len(self.movies)),
            "total_genres": len(genre_counter),
            "average_rating": round(float(ratings.mean()), 2) if not ratings.empty else None,
            "most_common_genres": genre_counter.most_common(10),
            "top_actors": actor_counter.most_common(10),
            "top_directors": director_counter.most_common(10),
            "rating_histogram": ratings.round(1).tolist(),
            "popularity_histogram": popularity.round(2).tolist(),
        }

    def chart_data(self) -> dict[str, Any]:
        analytics = self.analytics()
        return {
            "genres": [
                {"label": label, "value": value}
                for label, value in analytics["most_common_genres"]
            ],
            "actors": [
                {"label": label, "value": value}
                for label, value in analytics["top_actors"]
            ],
            "directors": [
                {"label": label, "value": value}
                for label, value in analytics["top_directors"]
            ],
            "ratings": analytics["rating_histogram"],
            "popularity": analytics["popularity_histogram"],
        }

    def _counter_from_list_column(self, column: str) -> Counter[str]:
        counter: Counter[str] = Counter()
        for value in self.movies[column]:
            if isinstance(value, list):
                counter.update(str(item) for item in value if item)
        return counter
