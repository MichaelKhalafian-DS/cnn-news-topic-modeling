import os
import logging
import time
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import STOPWORDS
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel


# Settings
os.chdir(os.path.dirname(os.path.abspath(__file__)))

data_file = "CNN_Articels_clean.csv"
articles_per_year = 500
topic_counts = [5, 10, 15, 20]
passes = 10


# Create output folder and training log
output = os.path.join(
    "results",
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

os.makedirs(output, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(output, "training.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logging.getLogger("gensim").setLevel(logging.WARNING)
logging.captureWarnings(True)

start = time.time()


# ==========================================
# 1. Load and inspect the dataset
# ==========================================

logging.info("Loading dataset: %s", data_file)

df = pd.read_csv(data_file, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

logging.info("Dataset shape: %s", df.shape)
logging.info("Missing values:\n%s", df.isnull().sum())

df["year"] = pd.to_datetime(
    df["date_published"],
    errors="coerce",
    format="mixed",
    utc=True
).dt.year

df = df.dropna(subset=["article_text", "year"])

df = df[df["year"].between(2016, 2022)]


# ==========================================
# 2. Sample articles from each year
# ==========================================

samples = []

for year in range(2016, 2023):

    group = df[df["year"] == year]

    year_sample = group.sample(
        n=min(articles_per_year, len(group)),
        random_state=42
    )

    samples.append(year_sample)

sample = pd.concat(samples, ignore_index=True)

logging.info(
    "Sample counts:\n%s",
    sample["year"].value_counts().sort_index()
)


# ==========================================
# 3. Text preprocessing
# ==========================================

extra_stopwords = {
    "cnn", "said", "say", "says",
    "also", "would", "could", "one",
    "like", "new", "get"
}


def preprocess(text):

    tokens = simple_preprocess(
        str(text),
        deacc=True,
        min_len=3,
        max_len=25
    )

    tokens = [
        word for word in tokens
        if word not in STOPWORDS
        and word not in extra_stopwords
    ]

    return tokens


logging.info("Preprocessing articles")

texts = [
    preprocess(text)
    for text in sample["article_text"]
]


# ==========================================
# 4. Create dictionary and corpus
# ==========================================

dictionary = Dictionary(texts)

dictionary.filter_extremes(
    no_below=5,
    no_above=0.5,
    keep_n=5000
)

corpus = [
    dictionary.doc2bow(text)
    for text in texts
]

# Remove empty documents
valid = [
    i for i, bow in enumerate(corpus)
    if bow
]

if not valid:
    raise ValueError(
        "No usable documents after preprocessing."
    )

sample = sample.iloc[valid].reset_index(drop=True)

corpus = [corpus[i] for i in valid]

texts = [
    [word for word in texts[i]
     if word in dictionary.token2id]
    for i in valid
]

# Save dictionary
dictionary.save(
    os.path.join(output, "dictionary.gensim")
)

logging.info("Documents: %d", len(corpus))
logging.info("Vocabulary size: %d", len(dictionary))
logging.info("Training passes: %d", passes)


# ==========================================
# 5. Train and evaluate LDA models
# ==========================================

results = []

best_score = -np.inf
best_model = None

for k in topic_counts:

    logging.info("Training model with %d topics", k)

    model_start = time.time()

    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=k,
        random_state=42,
        passes=passes,
        iterations=50,
        alpha="auto",
        chunksize=500,
        eval_every=None
    )

    # Save the trained model immediately
    model.save(
        os.path.join(output, f"lda_{k}.gensim")
    )

    logging.info(
        "Saved %d-topic model (%.1f seconds)",
        k,
        time.time() - model_start
    )

    # Calculate coherence score
    coherence_model = CoherenceModel(
        model=model,
        texts=texts,
        dictionary=dictionary,
        coherence="c_v",
        processes=1
    )

    score = coherence_model.get_coherence()

    logging.info(
        "Topics: %d | Coherence: %.4f",
        k,
        score
    )

    results.append({
        "topics": k,
        "coherence": score
    })

    # Save evaluation results after each model
    pd.DataFrame(results).to_csv(
        os.path.join(output, "coherence_results.csv"),
        index=False
    )

    # Save the best model
    if np.isfinite(score) and score > best_score:

        best_score = score
        best_model = model

        best_model.save(
            os.path.join(output, "best_model.gensim")
        )

        logging.info(
            "New best model: %d topics",
            k
        )


if best_model is None:
    raise ValueError(
        "No valid coherence scores. "
        "Candidate models are still saved."
    )

logging.info(
    "Best model: %d topics",
    best_model.num_topics
)

logging.info(
    "Best coherence score: %.4f",
    best_score
)


# ==========================================
# 6. Display and save discovered topics
# ==========================================

rows = []

for topic_id, keywords in best_model.print_topics(
    num_topics=-1,
    num_words=10
):

    logging.info(
        "Topic %d: %s",
        topic_id + 1,
        keywords
    )

    rows.append({
        "topic": topic_id + 1,
        "keywords": keywords
    })

pd.DataFrame(rows).to_csv(
    os.path.join(output, "topics.csv"),
    index=False
)


# ==========================================
# 7. Visualize coherence scores
# ==========================================

scores = pd.DataFrame(results)

plt.figure(figsize=(8, 4))

plt.plot(
    scores["topics"],
    scores["coherence"],
    marker="o"
)

plt.xlabel("Number of Topics")
plt.ylabel("Coherence Score")
plt.title("LDA Model Comparison")
plt.tight_layout()

plt.savefig(
    os.path.join(output, "coherence.png"),
    dpi=150
)


# ==========================================
# 8. Analyze topic trends over time
# ==========================================

probabilities = []

for bow in corpus:

    document_topics = best_model.get_document_topics(
        bow,
        minimum_probability=0
    )

    probabilities.append([
        probability
        for topic_id, probability in document_topics
    ])

topic_df = pd.DataFrame(
    probabilities,
    columns=[
        f"Topic {i + 1}"
        for i in range(best_model.num_topics)
    ]
)

topic_df["year"] = sample["year"].to_numpy()

yearly = topic_df.groupby("year").mean()

yearly.to_csv(
    os.path.join(output, "yearly_topics.csv")
)


# Topic changes between first and last year
changes = yearly.iloc[-1] - yearly.iloc[0]

changes.sort_values(ascending=False).to_csv(
    os.path.join(output, "topic_changes.csv"),
    header=["change"]
)


# Visualize yearly topic trends
yearly.plot(
    figsize=(12, 6),
    marker="o"
)

plt.ylabel("Mean Topic Probability")
plt.xlabel("Year")
plt.title("Topic Prevalence by Year")

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()

plt.savefig(
    os.path.join(output, "yearly_topics.png"),
    dpi=150
)


# ==========================================
# 9. Training completed
# ==========================================

logging.info(
    "Finished in %.1f seconds",
    time.time() - start
)

logging.info(
    "All results saved to: %s",
    output
)

plt.show()
