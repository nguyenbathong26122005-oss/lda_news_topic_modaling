import re
import nltk
from nltk.corpus import stopwords
from pyvi import ViTokenizer

nltk.download('stopwords', quiet=True)

def preprocess_texts(texts, lang='vietnamese'):
    """
    Làm sạch + tách từ ghép tiếng Việt bằng underthesea.
    """
    stop_words = set(stopwords.words(lang)) if lang == 'english' else set()
    cleaned_texts = []

    for text in texts:
        text = re.sub(r'[^a-zA-ZÀ-ỹ\s]', ' ', text)  # bỏ ký tự đặc biệt
        text = text.lower().strip()
        # ✅ Tách từ ghép tiếng Việt:
        text = ViTokenizer.tokenize(text)
        tokens = [w for w in text.split() if w not in stop_words and len(w) > 1]
        cleaned_texts.append(" ".join(tokens))

    return cleaned_texts
