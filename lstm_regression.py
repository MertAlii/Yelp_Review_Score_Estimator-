"""
Problem Tanımı: Yorumlardan -> puan tahmini (1-5), Regresyon problemleri
    - Çok iyiydi çok memnun kaldım -> 4.5
    - Berbattı, Bir daha gelmem -> 1.2

    Veri seti: Yelp dataset, Huggingface
        - Text: Yorumlar
        - Label: Puanlar
        - https://huggingface.co/datasets/Yelp/yelp_review_full

LSTM: 
    - Bir yorumu baştan sona okur, sonrasında yorumun genel 
        anlamına karşılık gelen puanını çıkartır

"""

# Import library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle # Tokenizer'ı kaydetmek için
from sklearn.model_selection import train_test_split # Veriyi eğitim ve test olmak üzere 2'ye ayır
from sklearn.preprocessing import MinMaxScaler # Normalization
from tensorflow.keras.preprocessing.text import Tokenizer # Tokenization
from tensorflow.keras.preprocessing.sequence import pad_sequences # Padding
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.losses import MeanSquaredError 
from tensorflow.keras.metrics import MeanAbsoluteError # 


print("Veri seti yükleniyor...")

splits = {'train': 'yelp_review_full/train-00000-of-00001.parquet', 'test': 'yelp_review_full/test-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/Yelp/yelp_review_full/" + splits["train"])

print("Veri seti yüklendi!")


print(df.head())

# Etiketleri 0-4'ten 1-5'e çevir
df['label'] = df['label'] + 1

# Data preprocessing
texts = df["text"].values # Yorumlar
labels = df["label"].values # Puanlar

# Tokenizer: Metni sayılara çevirir
# Num_words: En sık kullanılan 10000 kelimeyi alır
# OOV_token: Kelime bulunamazsa <OOV> tokenini kullanır
tokenizer = Tokenizer(num_words= 10000, oov_token="<OOV>")

# Metni sayılara dönüştür
tokenizer.fit_on_texts(texts)

# Tokenizer'ı kaydet
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Yorumları dizi haline getir
sequences = tokenizer.texts_to_sequences(texts)

# Tüm dizileri sabit uzunluğa getir (Padding)
padding_sequences = pad_sequences(sequences, maxlen = 100, padding = "post", truncating = "post")

# Etiketler 0 ile 5 arasında, Normalization ile 0 ile 1 arasında alalım 
scaler = MinMaxScaler()
labels_scaler = scaler.fit_transform(labels.reshape(-1,1))

# Eğitim ve test verisini ayır
x_train, x_test, y_train, y_test = train_test_split(padding_sequences, labels_scaler, test_size=0.2, random_state=42)
print(f"x_train shape: {x_train.shape}")
print(f"x_train: {x_train[:2]}")
print(f"y_train shape: {y_train.shape}")
print(f"y_train: {y_train[:2]}")


# LSTM tabanlı regresyon modeli
model = Sequential()

# Embedding katmanı: Kelime indexlerini vektör uzayına dönüştür
# Input_dim: 10000 --> Kelime sayısı
# Output_dim: 128 --> Kelime vektörünün boyutu
# Input_length: 100 --> Yorumun uzunluğu
model.add(Embedding(input_dim=10000, output_dim=128, input_length=100))

# LSTM katmanı: Yorumun genel anlamını yakalar
model.add(LSTM(128)) # 128 : LSTM hücresi sayısı

# Tam bağlı (Dense) katmanı: 64 neuron, relu aktivasyonu ile
model.add(Dense(64, activation="relu"))

# Çıkış katmanı (Output Layer) 
model.add(Dense(1,activation = "linear")) # relu, tanh, sigmoid, softmax, linear


# Model compile and training
model.compile(
    optimizer = "adam", # Adaptif öğrenme algoritması
    loss = MeanSquaredError(), # Ortalama karesel hata
    metrics = [MeanAbsoluteError()] # Ortalama mutlak hata
)

# Modelin eğitilmesi
history = model.fit(
    x_train,
    y_train,
    epochs = 3,
    batch_size = 64,
    validation_split = 0.2
)

# Modelin değerlendirilmesi
loss, mae = model.evaluate(x_test, y_test)
print(f"Test Loss: {loss}")
print(f"Test MAE: {mae}")

# Tahmin yap
predictions = model.predict(x_test)

# Tahminleri orijinal ölçeğe geri çevir
predictions_original = scaler.inverse_transform(predictions)
y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1))

# Tahminleri görselleştir
plt.figure(figsize=(10, 6))
plt.scatter(y_test_original, predictions_original, alpha=0.3)
plt.plot([1, 5], [1, 5], color='red', linestyle='--') # İdeal çizgi
plt.xlabel("Gerçek Puan")
plt.ylabel("Tahmin Edilen Puan")
plt.title("Yorum Puanı Tahmini (LSTM Regresyon)")
plt.grid(True)
plt.show()

# Eğitim kayıp grafiğini görselleştir
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.show()

# Modeli kaydet
model.save("lstm_regression_model.h5")
print("Model başarıyla kaydedildi!")
