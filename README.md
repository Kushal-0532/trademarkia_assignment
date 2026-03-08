# Newsgroups Semantic Search

A FastAPI service for semantic search over the [20 Newsgroups](http://qwone.com/~jason/20Newsgroups/) dataset, with a cluster-aware semantic cache to keep repeated/similar queries fast.

---

## How it works

On startup the app does four things:

1. Reads all posts from `Dataset/20_newsgroups.tar.gz`, strips headers, quoted lines, signatures, and noise (emails, URLs), then lemmatizes what's left
2. Embeds every post with `all-MiniLM-L6-v2` into 384-dim unit vectors
3. Fits a GMM (k=14) over those vectors — k was picked by NMI sweep in `testing.ipynb`
4. Loads everything into an in-memory ChromaDB HNSW index

After that it's ready to serve queries.

## The cache

The semantic cache is the main design point. Instead of a flat lookup over all cached queries, entries are bucketed by GMM cluster — so a lookup only scans ~1/14th of the cache. Within a bucket, cosine similarity ≥ 0.85 counts as a hit. Each bucket holds at most 50 entries (LRU eviction via `OrderedDict`).

## API

| Method | Path | What it does |
|--------|------|--------------|
| `POST` | `/query` | Search for similar posts. Body: `{"query": "..."}` |
| `GET` | `/cache/stats` | Hit/miss counts and hit rate |
| `DELETE` | `/cache` | Clear the cache |

### Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "best graphics card for gaming"}'
```

Response:

```json
{
  "query": "best graphics card for gaming",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": 0.7123,
  "result": "post 1 body | post 2 body | post 3 body",
  "dominant_cluster": 3
}
```

## Setup

```bash
pip install -r requirements.txt
uvicorn app:app
```

The first startup takes ~15–30 min on CPU (embedding ~18k posts). Subsequent queries are fast.

## Files

```
app.py              main application
testing.ipynb       hyperparameter sweeps (k, threshold, covariance type)
requirements.txt
Dataset/
  twenty+newsgroups/
    20_newsgroups.tar.gz
```
