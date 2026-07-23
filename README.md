# Spam Email Classifier

This project trains a machine learning model to classify emails/messages as either **Spam** or **Ham** (Not Spam). 
It uses the UCI SMS Spam Collection dataset and tests two algorithms: Multinomial Naive Bayes and Linear Support Vector Machine (SVM). The best-performing model is saved and used for future predictions.

## Setup

1. Create a virtual environment (optional but recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download required NLTK data:
   ```python
   import nltk
   nltk.download('stopwords')
   nltk.download('punkt')
   ```

## Usage

### Training the Model

To download the dataset, preprocess the text, extract TF-IDF features, train the models, and save the best one:

```bash
python main.py train
```
*This will create a `data/` directory with the dataset and a `models/` directory with the saved model and vectorizer (`.pkl` files).*

### Predicting New Messages

Once trained, you can predict whether a custom string is Spam or Ham:

```bash
python main.py predict "Congratulations! You've won a $1000 Walmart gift card. Click here to claim."
```

```bash
python main.py predict "Hey, are we still meeting for lunch today?"
```

## Running Tests

To run the unit tests, use pytest:

```bash
pytest tests/
```
