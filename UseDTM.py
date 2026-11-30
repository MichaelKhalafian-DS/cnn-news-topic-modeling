import os
import pandas as pd

from gensim.models import LdaSeqModel


# 1. Load saved Dynamic Topic Model

os.chdir(os.path.dirname(os.path.abspath(__file__)))

model = LdaSeqModel.load(
    "DTM_results/dtm_model.gensim"
)

years = pd.read_csv(
    "DTM_results/time_slices.csv"
)["year"].tolist()

print("Dynamic Topic Model loaded successfully!")
print("Available years:", years)
print("Number of topics:", model.num_topics)


# 2. Explore topics by year

while True:

    value = input("\nEnter a year or type quit: ")

    if value.lower().strip() == "quit":
        break

    try:
        year = int(value)

    except ValueError:
        print("Please enter a valid year.")
        continue

    if year not in years:
        print("Year not available.")
        continue

    time_id = years.index(year)

    print(f"\nDiscovered Topics for {year}")
    print("=" * 50)

    for topic_id in range(model.num_topics):

        words = model.print_topic(
            topic=topic_id,
            time=time_id,
            top_terms=10
        )

        print(f"\nTopic {topic_id + 1}:")

        print(", ".join(
            word for word, probability in words
        ))

print("Program closed.")
