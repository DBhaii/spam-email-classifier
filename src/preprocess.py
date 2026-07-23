import os
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Ensure NLTK uses the local data directory
nltk_data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'nltk_data')
if nltk_data_dir not in nltk.data.path:
    nltk.data.path.append(nltk_data_dir)

# Initialize stemmer globally to save time during row-by-row application
stemmer = PorterStemmer()

def clean_text(text):
    """
    Cleans a text string by:
    1. Lowercasing
    2. Removing punctuation
    3. Removing stopwords
    4. Stemming words
    """
    # 1. Lowercase
    text = str(text).lower()
    
    # 2. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 3. Tokenize (split by space)
    words = text.split()
    
    # 4. Remove stopwords & stem
    # Ensure stopwords are downloaded first
    try:
        stop_words = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords')
        stop_words = set(stopwords.words('english'))
        
    cleaned_words = [stemmer.stem(w) for w in words if w not in stop_words]
    
    return ' '.join(cleaned_words)

def preprocess_dataframe(df):
    """
    Applies text cleaning to the dataframe's 'message' column.
    Also converts string labels ('ham', 'spam') to binary (0, 1).
    """
    df = df.copy()
    print("Cleaning text data... this may take a few seconds.")
    df['clean_message'] = df['message'].apply(clean_text)
    
    # Convert labels: ham=0, spam=1
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    
    return df
