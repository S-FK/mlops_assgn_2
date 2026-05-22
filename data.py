# data.py — Data loading, sampling, train/test split, encoding
# Streams gzip-JSON reviews from the UCSD Goodreads URLs, caches to pickle
# splits 800/200 per genre, and returns tokenised PyTorch Dataset objects.
#
# UCSD Goodreads Genre Classification

import gzip
import json
import pickle
import random

import requests
from transformers import DistilBertTokenizerFast

from utils import GENRES, label2id, MyDataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "distilbert-base-cased"
MAX_LENGTH = 512

# Source: https://mengtingwan.github.io/data/goodreads.html#datasets
GENRE_URL_DICT = {
    "poetry":                 "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_poetry.json.gz",
    "children":               "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_children.json.gz",
    "comics_graphic":         "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_comics_graphic.json.gz",
    "fantasy_paranormal":     "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_fantasy_paranormal.json.gz",
    "history_biography":      "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_history_biography.json.gz",
    "mystery_thriller_crime": "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_mystery_thriller_crime.json.gz",
    "romance":                "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_romance.json.gz",
    "young_adult":            "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_young_adult.json.gz",
}


# ---------------------------------------------------------------------------
# Review loader — identical to load_reviews() in the starter notebook
# ---------------------------------------------------------------------------

def load_reviews(url, head=10000, sample_size=2000):
    """Stream reviews from URL; return a random sample of size sample_size."""
    reviews = []
    count   = 0

    response = requests.get(url, stream=True)
    print(response)
    with gzip.open(response.raw, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            reviews.append(d["review_text"])
            count += 1
            if head is not None and count >= head:
                break

    return random.sample(reviews, min(sample_size, len(reviews)))


# ---------------------------------------------------------------------------
# Main pipeline function
# ---------------------------------------------------------------------------

def build_datasets(
    cache_file="genre_reviews_dict.pickle",
    head=10000,
    sample_size=2000,
    n_per_genre=1000,
    model_name=MODEL_NAME,
    max_length=MAX_LENGTH,
):
    """
    Load (or restore from cache), split, tokenise, and return datasets.

    Returns
    -------
    train_dataset : MyDataset
    test_dataset  : MyDataset
    test_texts    : list[str]   — raw review strings for the test set
    test_labels   : list[str]   — string genre labels for the test set
    """

    # ------------------------------------------------------------------
    # 1. Load reviews (cache to pickle to avoid re-downloading)
    # ------------------------------------------------------------------
    try:
        genre_reviews_dict = pickle.load(open(cache_file, "rb"))
        print(f"[data] Loaded reviews from cache: {cache_file}")
    except FileNotFoundError:
        print("[data] Cache not found — downloading reviews …")
        genre_reviews_dict = {}
        for genre, url in GENRE_URL_DICT.items():
            print(f"[data]   Loading: {genre}")
            genre_reviews_dict[genre] = load_reviews(url, head=head, sample_size=sample_size)
        pickle.dump(genre_reviews_dict, open(cache_file, "wb"))
        print(f"[data] Saved reviews to cache: {cache_file}")

    # ------------------------------------------------------------------
    # 2. Train / test split — exactly as in the starter notebook
    #    random.sample(reviews, n_per_genre)  →  first 800 train, last 200 test
    # ------------------------------------------------------------------
    train_texts, train_labels = [], []
    test_texts,  test_labels  = [], []

    for genre, reviews in genre_reviews_dict.items():
        reviews = random.sample(reviews, n_per_genre)
        split   = int(n_per_genre * 0.8)           # 800 train, 200 test (80/20)
        for review in reviews[:split]:
            train_texts.append(review)
            train_labels.append(genre)
        for review in reviews[split:]:
            test_texts.append(review)
            test_labels.append(genre)

    print(f"[data] Train: {len(train_texts)} | Test: {len(test_texts)}")

    # ------------------------------------------------------------------
    # 3. Load tokeniser
    # ------------------------------------------------------------------
    print(f"[data] Loading tokenizer: {model_name}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)

    # ------------------------------------------------------------------
    # 4. Encode texts — truncation + padding to max_length (as in notebook)
    # ------------------------------------------------------------------
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=max_length)
    test_encodings  = tokenizer(test_texts,  truncation=True, padding=True, max_length=max_length)

    # Convert string labels to integer ids
    train_labels_encoded = [label2id[y] for y in train_labels]
    test_labels_encoded  = [label2id[y] for y in test_labels]

    # ------------------------------------------------------------------
    # 5. Wrap in PyTorch Dataset objects
    # ------------------------------------------------------------------
    train_dataset = MyDataset(train_encodings, train_labels_encoded)
    test_dataset  = MyDataset(test_encodings,  test_labels_encoded)

    return train_dataset, test_dataset, test_texts, test_labels
