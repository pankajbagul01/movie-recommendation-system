"""Small TMDB API client with JSON file caching.

Set TMDB_API_KEY in the environment to enable live poster and metadata fetches.
Without a key, the app falls back to fields already present in the processed
dataset so the project remains demoable offline.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import requests


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
BASE_URL = "https://api.themoviedb.org/3"
IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w342"
PLACEHOLDER_POSTER = "/static/images/poster-placeholder.svg"


class TMDBClient:
    def __init__(
        self,
        api_key: str | None = None,
        cache_path: Path = MODEL_DIR / "tmdb_cache.json",
        ttl_days: int = 30,
        timeout: float = 5.0,
    ) -> None:
        self.api_key = api_key or os.getenv("TMDB_API_KEY", "")
        self.cache_path = cache_path
        ttl_days = int(os.getenv("TMDB_CACHE_TTL_DAYS", str(ttl_days)))
        self.ttl_seconds = ttl_days * 24 * 60 * 60
        self.timeout = timeout
        self.cache: dict[str, Any] = self._load_cache()

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        cached = self.cache.get(key)
        if not cached:
            return None
        if time.time() - cached.get("created_at", 0) > self.ttl_seconds:
            return None
        return cached.get("data")

    def _cache_set(self, key: str, data: dict[str, Any]) -> None:
        self.cache[key] = {"created_at": time.time(), "data": data}
        self._save_cache()

    def movie_details(self, movie: dict[str, Any]) -> dict[str, Any]:
        tmdb_id = movie.get("tmdb_id")
        title = str(movie.get("title") or "")
        key = f"id:{int(tmdb_id)}" if tmdb_id else f"title:{title.lower()}"
        cached = self._cache_get(key)
        if cached:
            return self._merge_fallback(movie, cached)

        if not self.api_key:
            return self._fallback(movie)

        try:
            data = self._fetch_by_id(int(tmdb_id)) if tmdb_id else self._fetch_by_title(title)
        except (requests.RequestException, TypeError, ValueError):
            return self._fallback(movie)

        if not data:
            return self._fallback(movie)

        normalized = self._normalize_tmdb_payload(data)
        self._cache_set(key, normalized)
        return self._merge_fallback(movie, normalized)

    def _fetch_by_id(self, tmdb_id: int) -> dict[str, Any] | None:
        response = requests.get(
            f"{BASE_URL}/movie/{tmdb_id}",
            params={"api_key": self.api_key, "language": "en-US"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def _fetch_by_title(self, title: str) -> dict[str, Any] | None:
        response = requests.get(
            f"{BASE_URL}/search/movie",
            params={"api_key": self.api_key, "query": title, "language": "en-US", "page": 1},
            timeout=self.timeout,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        if not results:
            return None
        return self._fetch_by_id(int(results[0]["id"]))

    def _normalize_tmdb_payload(self, data: dict[str, Any]) -> dict[str, Any]:
        poster_path = data.get("poster_path")
        return {
            "poster_url": f"{IMAGE_BASE_URL}{poster_path}" if poster_path else PLACEHOLDER_POSTER,
            "rating": data.get("vote_average"),
            "release_date": data.get("release_date"),
            "popularity": data.get("popularity"),
            "overview": data.get("overview"),
            "genres": [genre.get("name") for genre in data.get("genres", []) if genre.get("name")],
            "tmdb_url": f"https://www.themoviedb.org/movie/{data.get('id')}" if data.get("id") else "",
            "api_source": "tmdb",
        }

    def _fallback(self, movie: dict[str, Any]) -> dict[str, Any]:
        return {
            "poster_url": PLACEHOLDER_POSTER,
            "rating": movie.get("rating") or movie.get("vote_average"),
            "release_date": movie.get("release_date"),
            "popularity": movie.get("popularity"),
            "overview": movie.get("overview"),
            "genres": movie.get("genres") or [],
            "tmdb_url": "",
            "api_source": "local",
        }

    def _merge_fallback(self, movie: dict[str, Any], details: dict[str, Any]) -> dict[str, Any]:
        fallback = self._fallback(movie)
        merged = {**fallback, **{key: value for key, value in details.items() if value not in (None, "", [])}}
        return merged
