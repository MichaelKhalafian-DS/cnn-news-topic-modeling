# CNN News Topic Modeling

## Project Overview

A Natural Language Processing (NLP) and unsupervised
machine learning project using Latent Dirichlet
Allocation (LDA) and Dynamic Topic Modeling (DTM)
to discover hidden topics and analyze their evolution
across CNN news articles.

## Dataset

| Parameter | Value |
|---|---|
| Original dataset | 37,949 articles |
| Sample size | 3,500 articles |
| DTM training documents | 3,498 |
| Vocabulary size | 5,000 words |
| Time period | 2016–2022 |
| Time slices | 7 |

## Methodology

1. Data cleaning and preprocessing
2. Tokenization and stop-word removal
3. Dictionary creation and Bag-of-Words representation
4. LDA model training and comparison
5. Dynamic Topic Model training
6. Topic coherence evaluation
7. Temporal topic analysis
8. Model serialization and inference

## Machine Learning Models

### Latent Dirichlet Allocation (LDA)

- Compared models with 5, 10, 15 and 20 topics.
- Selected the best model using coherence scores.
- Saved the trained model for future inference.
- Supports topic analysis of new articles.

### Dynamic Topic Modeling (DTM)

- Trained a model with 20 latent topics.
- Used seven annual time slices.
- Applied Expectation-Maximization.
- Examined changes in topic vocabulary over time.
- Saved the trained model for future use.

## Results

| Metric | Result |
|---|---|
| DTM execution time | 289.44 minutes |
| 2022 coherence score | 0.5485 |
| Valid topics in 2022 | 20/20 |

The model discovered recognizable themes including
politics, healthcare, aviation, international affairs,
football, tennis and legal affairs.

### Healthcare Topic Evolution

| Year | Representative Keywords |
|---|---|
| 2016 | health, hospital, medical, patients |
| 2020 | health, coronavirus, covid, medical |
| 2022 | health, coronavirus, covid, cases |

The changing prominence of healthcare-related
terminology illustrates how Dynamic Topic Modeling
can capture temporal changes in news coverage.

## Visualizations

### Topic Coherence by Year

![Topic Coherence](coherence.png)

### Topic Evolution Over Time

![Topic Evolution](topic_evolution.png)

## Repository Structure

| File | Description |
|---|---|
| train.py | Standard LDA training |
| TrainDTM.py | Dynamic Topic Model training |
| UseModel.py | Topic inference for new articles |
| UseDTM.py | Historical topic exploration |
| results.zip | Saved LDA models and results |
| DTM_results.zip | Saved DTM model and results |
| coherence.png | Yearly coherence visualization |
| topic_evolution.png | Temporal topic visualization |
| requirements.txt | Python dependencies |

## Using the Pretrained Models

1. Download or clone this repository.
2. Extract both ZIP archives into the project directory.
3. Preserve the original folder structure.
4. Install the libraries listed in requirements.txt.
5. Run UseModel.py or UseDTM.py.

### Standard LDA

Run UseModel.py and enter a news article.

The model returns the three most relevant topics,
their estimated probabilities and associated keywords.

### Dynamic Topic Modeling

Run UseDTM.py and enter a year between 2016 and 2022.

The model displays the discovered topics and their
associated keywords for the selected year.

No dataset download or model retraining is required
when using the saved models.

Only load serialized models from trusted sources.

## Technologies Used

- Python
- Pandas
- NumPy
- Gensim
- Matplotlib
- SciPy

## Skills Demonstrated

- Natural Language Processing
- Unsupervised Machine Learning
- Text Preprocessing
- Feature Extraction
- Topic Modeling
- Temporal Data Analysis
- Model Evaluation
- Model Serialization
- Data Visualization
- Training Progress Logging

## Limitations

- Training uses a sample of the original dataset.
- Some topics contain website formatting artifacts.
- Some topics combine unrelated subjects.
- Coherence measures topic interpretability,
  not classification accuracy.
- Historical topic distributions are learned jointly
  and do not represent future predictions.

## Future Improvements

- Improve removal of website formatting artifacts.
- Experiment with larger training samples.
- Evaluate additional topic modeling configurations.
- Compare computational performance with Apache Spark
  for standard LDA and distributed text processing.

## Author

**Michael Khalafian**

Honours Bachelor of Data Science — Seneca Polytechnic

[GitHub Profile](https://github.com/MichaelKhalafian-DS)
