import string
import pandas as pd
from textblob import TextBlob


# 1- LOADING DATASET
csv_file_path = "movie_review.csv"
text_column_name = "text" 

try:
    df = pd.read_csv(csv_file_path)
    print(f" Veri başarıyla yüklendi! Toplam satır sayısı: {len(df)}")
except FileNotFoundError:
    print(
        f" Hata: '{csv_file_path}' dosyası bulunamadı. Lütfen dosya yolunu kontrol edin."
    )
    exit()


# 2- CLEANING TEXT
STOP_WORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "but",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "is",
    "are",
    "was",
    "were",
    "it",
    "this",
    "that",
}


def clean_text(text):
    """Metni küçük harfe çevirir, noktalama işaretlerini kaldırır

    ve etkisiz kelimeleri (stop words) filtreler.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove Punctuation
    # string.punctuation (!, ., ?, ...)
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Tokenization & Filtering
    words = text.split()
    cleaned_words = [word for word in words if word not in STOP_WORDS]

    return " ".join(cleaned_words)


print("Metin ön işleme adımı başlatılıyor...")
df["cleaned_text"] = df[text_column_name].apply(clean_text)


# 3- SENTIMENT ANALYSIS
def get_sentiment_label(text):
    """TextBlob kullanarak metnin polarite (duygu) skorunu hesaplar

    ve 'Positive', 'Negative' veya 'Neutral' olarak etiketler.
    """
    analysis = TextBlob(text)

    if analysis.sentiment.polarity > 0:
        return "Positive"
    elif analysis.sentiment.polarity < 0:
        return "Negative"
    else:
        return "Neutral"


print("Duygu analizi yapılıyor...")
df["Sentiment"] = df["cleaned_text"].apply(get_sentiment_label)


# FINAL:STATISTICS

print("\n=== ANALİZ SONUÇLARI VE İSTATİSTİKLER ===")
sentiment_counts = df["Sentiment"].value_counts()
sentiment_percentages = df["Sentiment"].value_counts(normalize=True) * 100

for label in ["Positive", "Negative", "Neutral"]:
    count = sentiment_counts.get(label, 0)
    percentage = sentiment_percentages.get(label, 0)
    print(f"{label}: {count} yorum ({percentage:.2f}%)")
