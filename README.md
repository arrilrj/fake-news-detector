# Fake News Detector

A machine learning project that reads a news article and estimates whether it looks like real or fake news. It includes a command-line tool and a small web page for trying it out.

## How It Works

1. The text is cleaned (lowercase, no links, no punctuation, no source tags such as "(Reuters)").
2. TF-IDF turns each article into numbers based on its words and word pairs.
3. Three classifiers are trained and compared: logistic regression, Naive Bayes and a linear SVM.
4. The one with the best F1 score is saved and used for predictions.
5. For every prediction the app also shows which words pushed the result towards fake or real.
