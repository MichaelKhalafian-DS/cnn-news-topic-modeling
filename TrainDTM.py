import os
import time
import logging

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import STOPWORDS
from gensim.corpora import Dictionary
from gensim.models import LdaSeqModel, CoherenceModel


# ==========================================
# Settings
# ==========================================

os.chdir(os.path.dirname(os.path.abspath(__file__)))

data_file = "CNN_Articels_clean.csv"

articles_per_year = 500
num_topics = 20
passes = 10

output = "DTM_results"

os.makedirs(output, exist_ok=True)


# ==========================================
# Training log
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(output, "training.log"),
            mode="a",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logging.captureWarnings(True)

start = time.time()


# ==========================================
# 1. Load dataset
# ==========================================

df = pd.read_csv(data_file, low_memory=False)

df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

logging.info("Dataset shape: %s", df.shape)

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

sample = sample.sort_values("year")
sample = sample.reset_index(drop=True)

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
# 4. Dictionary and bag of words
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
    raise ValueError("No usable documents.")

sample = sample.iloc[valid].reset_index(drop=True)

corpus = [corpus[i] for i in valid]

texts = [
    [word for word in texts[i]
     if word in dictionary.token2id]
    for i in valid
]

logging.info("Vocabulary size: %d", len(dictionary))
logging.info("Total documents: %d", len(corpus))


# ==========================================
# 5. Create time slices
# ==========================================

year_counts = (
    sample.groupby("year")
    .size()
    .sort_index()
)

years = year_counts.index.astype(int).tolist()
time_slices = year_counts.tolist()

assert sum(time_slices) == len(corpus)

logging.info("Years: %s", years)
logging.info("Time slices: %s", time_slices)


# ==========================================
# 6. Train Dynamic Topic Model
# ==========================================

logging.info("Starting Dynamic Topic Modeling")
logging.info("Number of topics: %d", num_topics)

dtm = LdaSeqModel(
    corpus=corpus,
    time_slice=time_slices,
    id2word=dictionary,
    num_topics=num_topics,
    passes=passes,
    random_state=42,
    lda_inference_max_iter=25,
    em_min_iter=6,
    em_max_iter=20,
    chunksize=100
)

# Save immediately after training

dtm.save(
    os.path.join(output, "dtm_model.gensim")
)

dictionary.save(
    os.path.join(output, "dictionary.gensim")
)

year_counts.to_csv(
    os.path.join(output, "time_slices.csv"),
    header=["documents"]
)

logging.info("Dynamic Topic Model saved successfully")

logging.info(
    "Training time: %.2f minutes",
    (time.time() - start) / 60
)


# ==========================================
# 7. Extract topics for each year
# ==========================================

topic_results = []

for time_id, year in enumerate(years):

    logging.info("Topics for year %d", year)

    for topic_id in range(num_topics):

        words = dtm.print_topic(
            topic=topic_id,
            time=time_id,
            top_terms=10
        )

        keywords = ", ".join(
            word for word, probability in words
        )

        logging.info(
            "Topic %d: %s",
            topic_id + 1,
            keywords
        )

        topic_results.append({
            "year": year,
            "topic": topic_id + 1,
            "keywords": keywords
        })

pd.DataFrame(topic_results).to_csv(
    os.path.join(output, "topics_by_year.csv"),
    index=False
)


# ==========================================
# 8. Evaluate topic coherence by year
# ==========================================

coherence_results = []

for time_id, year in enumerate(years):

    year_texts = [
        text for text, article_year
        in zip(texts, sample["year"])
        if article_year == year
    ]

    topics = []

    for topic_id in range(num_topics):

        words = dtm.print_topic(
            topic=topic_id,
            time=time_id,
            top_terms=10
        )

        topics.append([
            word for word, probability in words
        ])

    coherence_model = CoherenceModel(
        topics=topics,
        texts=year_texts,
        dictionary=dictionary,
        coherence="c_v",
        processes=1
    )

    topic_scores = coherence_model.get_coherence_per_topic()

    valid_scores = [
        score for score in topic_scores
        if np.isfinite(score)
    ]

    score = (
        np.mean(valid_scores)
        if valid_scores else np.nan
    )

    logging.info(
        "Year %d | Coherence: %.4f | Valid topics: %d/%d",
        year,
        score,
        len(valid_scores),
        num_topics
    )

    coherence_results.append({
        "year": year,
        "coherence": score,
        "valid_topics": len(valid_scores),
        "total_topics": num_topics
    })

coherence_df = pd.DataFrame(coherence_results)

coherence_df.to_csv(
    os.path.join(output, "coherence_by_year.csv"),
    index=False
)


# ==========================================
# 9. Topic distribution by year
# ==========================================

document_topics = []

for i in range(len(corpus)):

    probabilities = dtm.doc_topics(i)

    document_topics.append(probabilities)

topic_df = pd.DataFrame(
    document_topics,
    columns=[
        f"Topic {i + 1}"
        for i in range(num_topics)
    ]
)

topic_df["year"] = sample["year"].to_numpy()

yearly_topics = topic_df.groupby("year").mean()

yearly_topics.to_csv(
    os.path.join(output, "yearly_topic_distribution.csv")
)


# ==========================================
# 10. Visualizations
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    coherence_df["year"],
    coherence_df["coherence"],
    marker="o"
)

plt.xlabel("Year")
plt.ylabel("Coherence Score")
plt.title("Dynamic Topic Model Coherence by Year")
plt.xticks(years)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(output, "coherence.png"),
    dpi=150
)


yearly_topics.plot(
    figsize=(14, 7),
    marker="o"
)

plt.xlabel("Year")
plt.ylabel("Mean Topic Probability")
plt.title("Topic Evolution Across CNN News Articles")

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()

plt.savefig(
    os.path.join(output, "topic_evolution.png"),
    dpi=150
)


# ==========================================
# 11. Finish
# ==========================================

logging.info(
    "Total execution time: %.2f minutes",
    (time.time() - start) / 60
)

logging.info("All results saved in DTM_results")

plt.show()
