# Yelp Review Score Estimator (LSTM Regresyon)

Bu proje, Yelp veri setindeki metin tabanlı kullanıcı incelemelerini analiz ederek verilen puanı (1-5 arası) tahmin eden bir LSTM (Long Short-Term Memory) tabanlı regresyon modelini içerir.

## 📌 Proje Hakkında

Doğal Dil İşleme (NLP) yöntemleri kullanılarak geliştirilen bu model, kullanıcıların yazdığı metinleri analiz eder ve bu metinlere karşılık gelen memnuniyet puanını (yıldız sayısını) tahmin etmeye çalışır.

Proje akışı şu şekildedir:

1.  **Veri Yükleme:** Yelp Review Full veri seti kullanılır (yerel `train.parquet` veya Hugging Face üzerinden).
2.  **Ön İşleme:** Metinler tokenize edilir ve sabit uzunluğa (padding) getirilir. Etiketler (puanlar) 0-1 aralığına normalize edilir.
3.  **Model Eğitimi:** Embedding katmanı ve LSTM hücresi içeren bir Yapay Sinir Ağı (YSA) modeli eğitilir.
4.  **Değerlendirme:** Model test verisi üzerinde test edilir ve sonuçlar görselleştirilir.

## 📂 Dosya Yapısı

- `lstm_regression.py`: Modelin tanımlandığı, eğitildiği ve test edildiği ana Python betiği.
- `predict_review.py`: Eğitilmiş modeli kullanarak kullanıcının girdiği yeni yorumları puanlayan betik.
- `requirements.txt`: Projenin çalışması için gerekli kütüphanelerin listesi.
- `tokenizer.pkl`: Eğitilen tokenizer'ın yedeği.
- `lstm_regression_model.h5`: Eğitilmiş model dosyası.

## 🚀 Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install -r requirements.txt
```

## ▶️ Kullanım

### 1. Modeli Eğitme

Modeli eğitmek ve test grafiklerini görmek için:

```bash
python lstm_regression.py
```

Bu işlem sonunda model (`.h5`) ve tokenizer (`.pkl`) dosyaları oluşturulur.

### 2. Canlı Tahmin

Kendi yorumunuzu yazıp puan tahmini almak için şu komutu çalıştırabilirsiniz:

```bash
python predict_review.py
```

Örnek kullanım:

```text
Yorumunuzu girin: The food was absolutely amazing and the service was great!
Tahmin Edilen Puan: 4.69 / 5.0
```

### 3. Örnek Yorumlar

Modeli test ederken kullanabileceğiniz bazı örnek İngilizce yorumlar:

**🌟 Çok Olumlu**

- "Absolutely incredible experience! The staff was friendly and the food was delicious."
- "This is hands down the best place I have ever been to. Highly recommended!"
- "Everything was perfect from start to finish. I will definitely come back."

**🙂 Olumlu**

- "The food was good but the service was a bit slow. Overall a nice evening."
- "I enjoyed my meal, tasty burgers but a bit pricey for the portion size."
- "Nice atmosphere and decent coffee. Good place to study."

**😐 Nötr / Ortalama**

- "It was okay, nothing special. Not bad but not great either."
- "The pizza was average. I've had better, I've had worse."
- "Service was fast but the food lacked flavor. Just an average experience."

**🙁 Olumsuz**

- "I was disappointed. The food was cold and the waiter was rude."
- "Not worth the money. Small portions and tasteless food."
- "We waited for an hour and the order was still wrong."

**😡 Çok Olumsuz**

- "Terrible service! I will never come back here again. Avoid this place!"
- "The worst restaurant experience of my life. Disgusting food."
- "Horrible. Dirty tables and rude staff. Zero stars if I could."

## 🧠 Model Mimarisi

Model aşağıdaki katmanlardan oluşur:

1.  **Embedding Layer:** Kelimeleri vektör uzayına dönüştürür (10000 kelime hazinesi).
2.  **LSTM Layer:** 128 hücreli LSTM katmanı, metnin bağlamını yakalar.
3.  **Dense Layer:** 64 nöronlu (ReLU) ara katman.
4.  **Output Layer:** 1 nöronlu (Linear) çıkış katmanı.

## 📊 Sonuç Grafikleri ve Açıklamaları

Aşağıda modelin eğitim süreci ve performansını gösteren grafikler bulunmaktadır:

### Grafik 1: Tahmin Doğruluk Analizi

![Tahmin Saçılım Grafiği](1.png)

_Açıklama:_ Bu grafik (Scatter Plot), test setindeki **Gerçek Puanlar (X Eksen)** ile modelin **Tahmin Ettiği Puanları (Y Eksen)** karşılaştırır.

- Kırmızı kesik çizgi ideal tahmin doğrusudur. Noktalar bu çizgiye ne kadar yakınsa model o kadar başarılıdır.
- Örneğin; gerçekte 5 puan olan yorumlar için modelin tahminleri genellikle 4.0 - 5.0 aralığında yoğunlaşmıştır.

### Grafik 2: Eğitim ve Doğrulama Kaybı (Loss)

![Loss Grafiği](2.png)

_Açıklama:_ Bu grafik, modelin eğitim (training) ve doğrulama (validation) setleri üzerindeki hata oranının (Loss) **Epoch (Dönem)** sayısına göre değişimini gösterir.

- **Mavi Çizgi (Training Loss):** Modelin veriyi öğrendikçe hatasının nasıl düştüğünü gösterir.
- **Turuncu Çizgi (Validation Loss):** Modelin görmediği veriler üzerindeki performansıdır. İki çizginin birbirine yakın hareket etmesi modelin aşırı öğrenmediğini (overfitting olmadığını) işaret eder.
