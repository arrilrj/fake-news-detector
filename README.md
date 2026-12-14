# Fake News Detector

A machine learning project that reads a news article and estimates whether it looks like real or fake news. It includes a command-line tool and a small web page for trying it out.

## How It Works

1. The text is cleaned (lowercase, no links, no punctuation, no source tags such as "(Reuters)").
2. TF-IDF turns each article into numbers based on its words and word pairs.
3. Three classifiers are trained and compared: logistic regression, Naive Bayes and a linear SVM.
4. The one with the best F1 score is saved and used for predictions.
5. For every prediction the app also shows which words pushed the result towards fake or real.

## Setup and Usage

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

Other commands:

```
python -m src.cli                              # check text in the terminal
python -m unittest discover -s tests -t .      # run the tests
```

## Dataset

For real results, download the "Fake and Real News Dataset" from Kaggle and put `Fake.csv` and `True.csv` inside the `data/` folder. These files are large, so they are not stored in this repository.

If those files are missing, the project uses `data/sample_news.csv`, a tiny toy dataset that only exists so the project runs right after cloning. Scores on the toy data are not meaningful.

## Project Structure

```
app.py               Flask web app
src/config.py        Settings and paths
src/load_data.py     Loads the dataset
src/preprocess.py    Cleans text
src/split.py         Train/test split
src/features.py      TF-IDF features
src/models.py        Classifiers being compared
src/evaluate.py      Accuracy, precision, recall, F1
src/train.py         Trains and saves the best model
src/predict.py       Predicts and explains a result
src/cli.py           Terminal version
templates/ static/   Web page
tests/               Unit tests
```

## Limitations

- The model learns writing patterns (for example sensational wording), not facts. It cannot check whether a claim is true.
- Scores on the Kaggle dataset look very high because the real and fake articles come from different sources with different styles. Expect much lower accuracy on news from other places.
- Short or neutral-sounding misinformation can be missed, and real opinion pieces can be flagged by mistake.
- Use the result as a hint, and always verify important claims with trusted sources.
