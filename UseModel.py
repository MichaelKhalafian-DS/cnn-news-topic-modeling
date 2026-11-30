from pathlib import Path

from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import STOPWORDS


# 1. Load saved model and dictionary

root = Path(__file__).resolve().parent / "results"

folders = sorted(
    p for p in root.glob("*")
    if (p / "best_model.gensim").is_file()
)

if not folders:
    raise FileNotFoundError("No saved model found.")

model_folder = folders[-1]

model = LdaModel.load(
    str(model_folder / "best_model.gensim")
)

dictionary = Dictionary.load(
    str(model_folder / "dictionary.gensim")
)

print("Model loaded successfully!")
print("Number of topics:", model.num_topics)


# 2. Text preprocessing

extra_stopwords = {
    "cnn", "said", "say", "says",
    "also", "would", "could", "one",
    "like", "new", "get"
}


def preprocess(text):

    tokens = simple_preprocess(
        text,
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


# 3. Predict topics for new articles

while True:

    article = input(
        "\nEnter a news article (or type quit): "
    )

    if article.lower().strip() == "quit":
        break

    tokens = preprocess(article)

    bow = dictionary.doc2bow(tokens)

    if not bow:
        print("No recognized vocabulary.")
        continue

    topics = model.get_document_topics(
        bow,
        minimum_probability=0
    )

    topics = sorted(
        topics,
        key=lambda x: x[1],
        reverse=True
    )

    print("\nTop 3 Predicted Topics:")

    for topic_id, probability in topics[:3]:

        print(
            f"\nTopic {topic_id + 1}: "
            f"{probability:.2%}"
        )

        keywords = model.show_topic(
            topic_id,
            topn=8
        )

        print(
            "Keywords:",
            ", ".join(
                word for word, weight in keywords
            )
        )

print("Program closed.")
