
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np

def load_resources():
    print("Model ve Tokenizer yükleniyor...")
    try:
        model = tf.keras.models.load_model('lstm_regression_model.h5')
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
        return model, tokenizer
    except FileNotFoundError:
        print("Hata: Model dosyası (lstm_regression_model.h5) veya Tokenizer (tokenizer.pkl) bulunamadı.")
        print("Lütfen önce 'lstm_regression.py' dosyasını çalıştırarak modeli eğitin.")
        exit()

def predict_score(review_text, model, tokenizer):
    # 1. Metni tokenlere ayır
    sequences = tokenizer.texts_to_sequences([review_text])
    
    # 2. Padding (Eğitimdeki aynı parametreler: maxlen=100, padding='post')
    padded_sequence = pad_sequences(sequences, maxlen=100, padding='post', truncating='post')
    
    # 3. Modelden tahmin al (0-1 arasında ölçeklenmiş çıktı)
    prediction_scaled = model.predict(padded_sequence, verbose=0)[0][0]
    
    # 4. Ters Ölçekleme (Inverse Transform)
    # Eğitimde MinMaxScaler kullanıldı ve veriler 1-5 aralığındaydı.
    # X_std = (X - X.min) / (X.max - X.min) -> X_scaled = (Val - 1) / (5 - 1)
    # Val = X_scaled * 4 + 1
    prediction_original = (prediction_scaled * 4) + 1
    
    # Sınırları 1-5 arasında tut (isteğe bağlı, kırpma)
    prediction_original = np.clip(prediction_original, 1, 5)
    
    return prediction_original

if __name__ == "__main__":
    model, tokenizer = load_resources()
    
    print("\n--- Yelp Yorum Puanı Tahminleyicisi ---")
    print("Çıkış yapmak için 'q' tuşuna basınız.\n")
    
    while True:
        user_input = input("Yorumunuzu girin: ")
        
        if user_input.lower() == 'q':
            print("Çıkış yapılıyor...")
            break
            
        if not user_input.strip():
            continue
            
        score = predict_score(user_input, model, tokenizer)
        print(f"Tahmin Edilen Puan: {score:.2f} / 5.0")
        print("-" * 30)
