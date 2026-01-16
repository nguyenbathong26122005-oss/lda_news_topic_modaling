from sklearn.feature_extraction.text import CountVectorizer

def vectorize_texts(texts):
    vectorizer = CountVectorizer(max_df=0.9, min_df=2, stop_words='english')
    X = vectorizer.fit_transform(texts)
    return X, vectorizer