import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing import build_artifacts, load_sample_dataframes, prepare_movie_dataset  # noqa: E402
from recommendation_engine import MovieRecommender  # noqa: E402


class RecommendationPipelineTest(unittest.TestCase):
    def test_preprocessing_builds_tags(self):
        movies_raw, credits_raw = load_sample_dataframes()
        processed = prepare_movie_dataset(movies_raw, credits_raw)

        self.assertIn("tags", processed.columns)
        avatar = processed[processed["title"] == "Avatar"].iloc[0]
        self.assertEqual(avatar["cast"][:2], ["SamWorthington", "ZoeSaldana"])
        self.assertEqual(avatar["director"], "JamesCameron")
        self.assertIn("alien", avatar["tags"])

    def test_recommender_returns_similar_movies_and_handles_typos(self):
        movies_raw, credits_raw = load_sample_dataframes()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            build_artifacts(
                movies_raw,
                credits_raw,
                model_dir=tmp_path / "model",
                reports_dir=tmp_path / "reports",
                sample=True,
                generate_graphs=False,
            )
            engine = MovieRecommender(model_dir=tmp_path / "model")
            result = engine.recommend("Avatr", top_n=5)

            self.assertTrue(result["selected"]["was_corrected"])
            self.assertEqual(result["selected"]["title"], "Avatar")
            titles = [movie["title"] for movie in result["recommendations"]]
            self.assertIn("John Carter", titles)
            self.assertGreater(result["recommendations"][0]["similarity_score"], 0)


class FlaskRouteSmokeTest(unittest.TestCase):
    def test_main_routes_return_success(self):
        from app import app

        client = app.test_client()
        routes = ["/", "/recommendations?movie=Avatar", "/analytics", "/about", "/health"]

        for route in routes:
            with self.subTest(route=route):
                response = client.get(route)
                self.assertLess(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
