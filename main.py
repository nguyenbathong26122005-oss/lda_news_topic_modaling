from src.extract_content import extract_all_articles
from src.data_preprocess import preprocess_texts
from src.vectorize import vectorize_texts
from src.lda_model import train_lda_model
from src.visualize_topics import show_topics, save_visualization

def main():
    print("🚀 Bắt đầu chạy pipeline LDA Topic Modeling...\n")

    # 1️⃣ Tách nội dung HTML
    texts = extract_all_articles("data/html")
    print(f"✅ Đã đọc {len(texts)} bài báo.\n")

    # 2️⃣ Tiền xử lý
    cleaned_texts = preprocess_texts(texts)
    print("✅ Hoàn tất bước làm sạch dữ liệu.\n")

    # 3️⃣ Vector hóa
    X, vectorizer = vectorize_texts(cleaned_texts)
    print("✅ Đã vector hóa văn bản.\n")

    # 4️⃣ Huấn luyện LDA
    lda_model = train_lda_model(X, n_topics=5)
    print("✅ Huấn luyện mô hình LDA hoàn tất.\n")

    # 5️⃣ Hiển thị & lưu kết quả
    show_topics(lda_model, vectorizer)
    save_visualization(lda_model, X, vectorizer, "results/topic_distribution.png")

    print("\n🎉 Pipeline hoàn tất! Xem kết quả trong thư mục 'results'.")

if __name__ == "__main__":
    main()