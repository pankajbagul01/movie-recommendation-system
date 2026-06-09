"""Flask application for the content-based movie recommender."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, redirect, render_template, request, url_for

from recommendation_engine import ModelNotFoundError, MovieNotFoundError, MovieRecommender
from tmdb_client import TMDBClient

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - requirements.txt installs python-dotenv.
    load_dotenv = None


ROOT_DIR = Path(__file__).resolve().parent

if load_dotenv:
    load_dotenv(ROOT_DIR / ".env")


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "movie-rec-dev-secret")

    recommender: MovieRecommender | None
    model_error = ""
    try:
        recommender = MovieRecommender()
    except ModelNotFoundError as exc:
        recommender = None
        model_error = str(exc)

    tmdb_client = TMDBClient()

    def enrich(movie: dict[str, Any]) -> dict[str, Any]:
        details = tmdb_client.movie_details(movie)
        enriched = {**movie, **details}
        enriched["genres_display"] = ", ".join(enriched.get("genres") or movie.get("genres") or [])
        return enriched

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "model_ready": recommender is not None,
            "model_error": model_error,
            "sample_model": recommender.is_sample_model if recommender else False,
            "metadata": recommender.metadata if recommender else {},
        }

    @app.route("/")
    def index() -> str:
        trending = [enrich(movie) for movie in recommender.trending_movies(8)] if recommender else []
        titles = recommender.trending_titles(25) if recommender else []
        return render_template("index.html", trending=trending, titles=titles)

    @app.post("/recommend")
    def recommend_form():
        movie_name = request.form.get("movie", "").strip()
        if not movie_name:
            return redirect(url_for("index"))
        return redirect(url_for("recommendations", movie=movie_name))

    @app.get("/recommendations")
    def recommendations() -> str:
        movie_name = request.args.get("movie", "").strip()
        if not recommender:
            return render_template("recommendations.html", error=model_error, selected=None, recommendations=[])
        if not movie_name:
            return redirect(url_for("index"))
        try:
            result = recommender.recommend(movie_name, top_n=10)
        except MovieNotFoundError as exc:
            return render_template(
                "recommendations.html",
                error=f"Could not find '{exc.query}'. Try one of the suggestions below.",
                suggestions=exc.suggestions,
                selected=None,
                recommendations=[],
            )

        selected = enrich(result["selected"])
        recommended = [enrich(movie) for movie in result["recommendations"]]
        return render_template(
            "recommendations.html",
            selected=selected,
            recommendations=recommended,
            suggestions=[],
            error="",
        )

    @app.get("/analytics")
    def analytics() -> str:
        if not recommender:
            return render_template("analytics.html", analytics=None, chart_data={}, error=model_error)
        return render_template(
            "analytics.html",
            analytics=recommender.analytics(),
            chart_data=recommender.chart_data(),
            error="",
        )

    @app.get("/about")
    def about() -> str:
        return render_template("about.html")

    @app.get("/api/suggestions")
    def api_suggestions():
        if not recommender:
            return jsonify([])
        query = request.args.get("q", "")
        return jsonify(recommender.suggest_movies(query, limit=8))

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_ready": recommender is not None,
                "sample_model": recommender.is_sample_model if recommender else False,
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=True)
