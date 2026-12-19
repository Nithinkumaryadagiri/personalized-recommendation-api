# Personalized Recommendation API

A content-based recommendation system with a small JSON HTTP API, built with
**only the Python standard library** — no installation needed. It represents
items and user taste as tag vectors and ranks unseen items by cosine
similarity, with a small popularity bonus and a human-readable reason for
every recommendation.

> Learning project with synthetic sample data. It demonstrates the core
> ideas (vectors, cosine similarity, ranking, serving predictions over HTTP)
> in code that is easy to read and explain.

## Run it

```bash
python3 demo.py                 # command-line demo
python3 src/api.py              # HTTP API on localhost:8000
curl localhost:8000/health
curl -X POST localhost:8000/recommend -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","liked_item_ids":["m1"],"tag_weights":{"ai":0.5},"k":3}'
python3 -m unittest discover -s tests -v
```

Requires Python 3.10+. No dependencies (`requirements.txt` is intentionally empty).

## Structure

```
data/items.json        sample catalogue (id, title, tags, popularity)
src/recommender.py     user vector, cosine similarity, recommend()
src/api.py             JSON HTTP API (http.server): GET /health, POST /recommend
demo.py                runnable example
tests/                 unit tests
```

## How it works

1. **User vector** — average the tags of items the user liked, plus any
   explicit tag weights.
2. **Item vector** — one dimension per tag.
3. **Score** — cosine similarity between user and item vectors, plus
   `0.1 × popularity` as a tie-breaker.
4. **Explain** — each result lists the matched tags as its reason.

## Learning notes

- Cosine similarity measures the *angle* between vectors, so it compares
  taste direction rather than how many items a user liked.
- Content-based filtering needs no other users' data (no cold-start for
  new items), but cannot discover tastes outside the tag vocabulary.
- Natural next steps: collaborative filtering (user–user similarity),
  matrix factorisation, embeddings, and serving with FastAPI + Redis cache.
