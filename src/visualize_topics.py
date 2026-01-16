import os
import pandas as pd
import matplotlib.pyplot as plt

def show_topics(lda_model, vectorizer, top_n=10):
    """
    In ra top từ khóa của từng chủ đề và lưu vào file results/topics_summary.txt
    """
    os.makedirs("results", exist_ok=True)
    feature_names = vectorizer.get_feature_names_out()
    topic_list = []

    for i, topic in enumerate(lda_model.components_):
        top_words = [feature_names[j] for j in topic.argsort()[-top_n:]]
        topic_str = ", ".join(top_words)
        topic_list.append({"Topic": i + 1, "Keywords": topic_str})
        print(f"\n🔹 Chủ đề {i+1}:")
        print(topic_str)

    # Lưu ra file
    df = pd.DataFrame(topic_list)
    df.to_csv("results/topics_summary.txt", index=False, sep='\t')
    print("\n📁 Đã lưu danh sách chủ đề vào: results/topics_summary.txt")

def save_visualization(lda_model, X, vectorizer, output_path="results/topic_distribution.png"):
    """
    Vẽ biểu đồ cột thể hiện trọng số trung bình của mỗi chủ đề.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    topic_distribution = lda_model.transform(X)
    topic_means = topic_distribution.mean(axis=0)

    plt.figure(figsize=(8, 5))
    plt.bar(range(1, len(topic_means) + 1), topic_means, color="skyblue")
    plt.xlabel("Chủ đề")
    plt.ylabel("Trọng số trung bình")
    plt.title("Phân phối trọng số các chủ đề (LDA)")
    plt.savefig(output_path, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f"\n📊 Đã lưu biểu đồ chủ đề tại: {output_path}")
