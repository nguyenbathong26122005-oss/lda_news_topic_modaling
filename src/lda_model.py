from sklearn.decomposition import LatentDirichletAllocation
import pickle
import os

def train_lda_model(X, n_topics=5, save_path="models/lda_model.pkl"):
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=10,
        random_state=42,
        learning_method='batch'
    )
    lda.fit(X)

    # Lưu mô hình
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(lda, f)
    return lda