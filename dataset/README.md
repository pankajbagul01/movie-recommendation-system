# Dataset

Place the Kaggle TMDB 5000 dataset files here:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

The preprocessing pipeline merges the files on `title`, extracts genres, keywords,
top 3 cast members, director, and overview, then creates the `tags` feature used
by the content-based recommendation model.

For a quick smoke test without the Kaggle files:

```bash
python preprocessing.py --sample
```
