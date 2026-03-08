import re, string, sys, tarfile, time
from collections import OrderedDict
from pathlib import Path

import nltk
import numpy as np
import chromadb
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.mixture import GaussianMixture
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for r in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(r, quiet=True)

app = FastAPI()

# ── preprocessing constants ────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
MIN_TOKENS = 20

RE_QUOTE = re.compile(r'^\s*(>+|->+|\|)')
RE_SIG   = re.compile(r'^\s*--+\s*$')
RE_NOISE = re.compile(r'\S+@\S+|https?://\S+|www\.\S+')
RE_SPACE = re.compile(r'\s+')

# k=14 was chosen by a silhouette / BIC / NMI sweep (k=12..25) in testing.ipynb.
# NMI peaked at k=14 (0.6240) — it measures how well the clustering recovers
# the true categories, which is the only signal that actually matters here.
# silhouette and BIC both had their optima within one step of k=14.
N_CLUSTERS = 14

# similarity threshold for cache hits.
# explored in testing.ipynb — below ~0.82 false hits start appearing,
# above ~0.95 almost nothing matches. 0.85 is where hit rate stays high
# but the false-hit curve is still near zero.
THRESHOLD = 0.85

# ── module-level state (filled at startup) ────────────────────────────────────
embed_model = None
gmm         = None
collection  = None

# ── semantic cache ─────────────────────────────────────────────────────────────
# data structure: {cluster_id: OrderedDict({query_text: (embedding, result)})}
#
# on lookup we find the query's dominant GMM cluster and only scan that bucket,
# reducing comparisons from O(n) to roughly O(n/k).  at k=14 and a cache of
# a few thousand entries that's ~14x fewer comparisons per lookup.
# LRU eviction is handled by OrderedDict: move_to_end on access,
# popitem(last=False) when the bucket exceeds MAX_PER_BUCKET.
MAX_PER_BUCKET = 50
cache_buckets  = {}
_stats         = {'hits': 0, 'misses': 0}


def _cos(a, b):
    return float(np.dot(a, b))  # embeddings are unit-normalised so dot == cosine


def _get_cluster(vec):
    return int(np.argmax(gmm.predict_proba([vec])[0]))


def cache_lookup(qvec):
    k      = _get_cluster(qvec)
    bucket = cache_buckets.get(k, OrderedDict())
    best_sim, best_res, best_q = -1, None, None
    for q, (emb, res) in bucket.items():
        s = _cos(qvec, emb)
        if s > best_sim:
            best_sim, best_res, best_q = s, res, q
    if best_sim >= THRESHOLD:
        bucket.move_to_end(best_q)
        _stats['hits'] += 1
        return best_res, best_q, best_sim, k
    _stats['misses'] += 1
    return None, None, best_sim, k


def cache_store(query_text, qvec, result):
    k = _get_cluster(qvec)
    if k not in cache_buckets:
        cache_buckets[k] = OrderedDict()
    bucket = cache_buckets[k]
    bucket[query_text] = (qvec, result)
    bucket.move_to_end(query_text)
    if len(bucket) > MAX_PER_BUCKET:
        bucket.popitem(last=False)


# ── text preprocessing (mirrors testing.ipynb) ────────────────────────────────
def process(raw, category, file_id):
    lines = raw.splitlines()
    try:
        sep = next(i for i, l in enumerate(lines) if not l.strip())
    except StopIteration:
        sep = 0

    # strip RFC 1036 headers — From/Newsgroups fields trivially leak the category
    headers = {}
    for line in lines[:sep]:
        if ':' in line and not line[0].isspace():
            k, _, v = line.partition(':')
            headers[k.lower()] = v.strip()

    # drop quoted reply lines (>) and everything after the sig delimiter (--)
    body_lines, in_sig = [], False
    for line in lines[sep + 1:]:
        if RE_SIG.match(line):   in_sig = True
        if in_sig:               continue
        if RE_QUOTE.match(line): continue
        body_lines.append(line)

    body_clean = RE_SPACE.sub(' ', RE_NOISE.sub(' ', ' '.join(body_lines))).strip()
    if not body_clean:
        return None

    lowered = ''.join(c if c in string.ascii_lowercase + string.digits else ' '
                      for c in body_clean.lower())
    tokens = [lemmatizer.lemmatize(t) for t in word_tokenize(lowered)
              if t not in STOP_WORDS and len(t) > 2 and not t.isdigit()]
    if len(tokens) < MIN_TOKENS:
        return None

    return {
        'file_id':    file_id,
        'category':   category,
        'subject':    headers.get('subject', ''),
        'body_clean': body_clean,
    }


# ── startup ────────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global embed_model, gmm, collection

    tar_path = next(Path('Dataset').rglob('20_newsgroups.tar.gz'), None)
    if tar_path is None:
        raise RuntimeError("Dataset/20_newsgroups.tar.gz not found — check your Dataset/ folder")

    # 1. preprocess
    print("\n[1/4] Loading and preprocessing dataset...", flush=True)
    t0 = time.perf_counter()
    records = []
    with tarfile.open(tar_path, 'r:gz') as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if len(parts) != 3 or not parts[2].isdigit():
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            raw = f.read().decode('latin-1')
            rec = process(raw, parts[1], int(parts[2]))
            if rec:
                records.append(rec)
    print(f"     {len(records):,} posts kept  ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. embed
    # all-MiniLM-L6-v2: fast enough on CPU, fine-tuned on forum/QA text so it
    # handles newsgroup jargon well. collapses domain synonyms into the same
    # region — exactly what semantic clustering needs. see testing.ipynb.
    print("[2/4] Embedding (this takes ~15-30 min on CPU, hang tight)...", flush=True)
    t0 = time.perf_counter()
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    texts = [(r['subject'] + ' ' + r['body_clean']).strip() for r in records]
    X = embed_model.encode(texts, batch_size=256, show_progress_bar=True,
                           normalize_embeddings=True)
    print(f"     shape={X.shape}  ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. cluster
    # covariance_type='diag': 'full' is numerically unstable at 384 dims,
    # 'spherical' loses expressiveness on dense sentence embeddings.
    # diag gives each cluster its own axis-aligned ellipsoid — stable and fast.
    print(f"[3/4] Fitting GMM  k={N_CLUSTERS}...", flush=True)
    t0 = time.perf_counter()
    gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type='diag',
                          random_state=42, n_init=3)
    labels = gmm.fit_predict(X)
    print(f"     done  ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. vector db
    # ChromaDB in-memory with HNSW cosine. chose it over FAISS because the
    # where= metadata filter lets us narrow retrieval to a single cluster in
    # one call — FAISS would need a separate index per cluster for the same thing.
    print("[4/4] Building ChromaDB collection...", flush=True)
    t0 = time.perf_counter()
    client     = chromadb.Client()
    collection = client.create_collection("newsgroups", metadata={"hnsw:space": "cosine"})
    ids   = [str(i) for i in range(len(records))]
    docs  = [r['body_clean'] for r in records]
    metas = [{'category': r['category'], 'cluster': int(labels[i])}
             for i, r in enumerate(records)]
    BATCH = 1000
    for i in range(0, len(docs), BATCH):
        collection.add(
            ids=ids[i:i+BATCH],
            documents=docs[i:i+BATCH],
            embeddings=X[i:i+BATCH].tolist(),
            metadatas=metas[i:i+BATCH],
        )
    print(f"     {collection.count():,} docs stored  ({time.perf_counter()-t0:.1f}s)", flush=True)
    print("\nReady — listening for requests.\n", flush=True)


# ── request schema ─────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str


# ── endpoints ──────────────────────────────────────────────────────────────────
@app.post("/query")
def query_endpoint(req: QueryRequest):
    qvec = embed_model.encode([req.query], normalize_embeddings=True)[0]
    res, matched_q, sim, cluster = cache_lookup(qvec)

    if res is not None:
        return {
            "query":            req.query,
            "cache_hit":        True,
            "matched_query":    matched_q,
            "similarity_score": round(float(sim), 4),
            "result":           res,
            "dominant_cluster": cluster,
        }

    # cache miss — retrieve top 3 from ChromaDB and store for next time
    top3   = collection.query(query_embeddings=[qvec.tolist()], n_results=3)
    result = ' | '.join(top3['documents'][0])
    cache_store(req.query, qvec, result)

    return {
        "query":            req.query,
        "cache_hit":        False,
        "matched_query":    None,
        "similarity_score": round(float(sim), 4),
        "result":           result,
        "dominant_cluster": cluster,
    }


@app.get("/cache/stats")
def get_stats():
    total = _stats['hits'] + _stats['misses']
    return {
        "total_entries": sum(len(b) for b in cache_buckets.values()),
        "hit_count":     _stats['hits'],
        "miss_count":    _stats['misses'],
        "hit_rate":      round(_stats['hits'] / total, 3) if total else 0.0,
    }


@app.delete("/cache")
def flush_cache():
    cache_buckets.clear()
    _stats['hits']   = 0
    _stats['misses'] = 0
    return {"status": "cache cleared"}
