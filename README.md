# Emotion Classifier (Deep Learning NLP)


A multi-class text emotion classification project built with **TensorFlow / Keras** that classifies English text into **6 emotions** (`joy`, `sadness`, `anger`, `fear`, `love`, `surprise`) using the Hugging Face `dair-ai/emotion` dataset.

Streamlit web app: "https://emotion-classifier-fpxz8zwc3kjsaennw3hdfc.streamlit.app/"

## Dataset Overview
- **Source:** `dair-ai/emotion` (loaded via Hugging Face `datasets`)
- **Splits:** `16,000` train · `2,000` validation · `2,000` test (`0` missing values)
- **Class Distribution (Train Set):**

| Emotion | Samples |
| `joy` | 5,362 |
| `sadness` | 4,666 |
| `anger` | 2,159 |
| `fear` | 1,937 |
| `love` | 1,304 |
| `surprise` | 572 |

## Preprocessing & Training Setup
1. **Tokenization:** Keras `Tokenizer(num_words=60000, oov_token='<unk>')` fitted on the training corpus.
2. **Sequence Padding:** Post-padded all sequences to `maxlen=66` (matching the maximum training sequence length; test max is `61`).
3. **Class Imbalance Handling:** Computed balanced class weights using `sklearn.utils.class_weight.compute_class_weight(class_weight='balanced')`.
4. **Training Configuration:** `adam` optimizer, `sparse_categorical_crossentropy` loss, `batch_size=150`, up to `10` epochs, and `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`.

## Model Comparison (Test Set)

Four recurrent neural network architectures were trained and evaluated on the 2,000-sample test set:

| Model | Embedding Dim | Architecture | Test Accuracy | Test Loss |
| **SimpleRNN** | 128 | SimpleRNN(128) → Dropout(0.5) → SimpleRNN(64) → Dropout(0.5) → Dense(6) | 15.70% | 1.7827 |
| **LSTM** | 128 | LSTM(128) → Dropout(0.5) → LSTM(64) → Dropout(0.5) → Dense(6) | 34.75% | 1.7791 |
| **GRU** | 128 | GRU(128) → Dropout(0.5) → GRU(64) → Dropout(0.5) → Dense(6) | 34.75% | 1.7722 |
| **BiGRU (Best)** | 300 | BiGRU(128) → Dropout(0.5) → BiGRU(64) → Dropout(0.5) → Dense(6) | **89.40%** | **0.3045** |

Switching to a **Bidirectional GRU** with 300-dimensional embeddings jumped test accuracy from `34.75%` to **`89.40%`** by capturing both forward and backward context across each sentence.

## Project Structure
```text
Emotion-Classifier/
├── Code/
│   └── main.ipynb                 # Data loading, EDA, model training & evaluation
├── Artifacts/
│   ├── BiGRU_Modle.keras          # Saved best BiGRU model
│   └── tokenizer.pkl              # Fitted Keras Tokenizer
└── README.md
```

## Quick Inference Example
```python
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

label_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]

model = load_model("Artifacts/BiGRU_Modle.keras")
with open("Artifacts/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

texts = ["I am so excited for this new project!"]
seq = tokenizer.texts_to_sequences(texts)
padded = pad_sequences(seq, maxlen=66, padding="post", truncating="post")

pred_idx = np.argmax(model.predict(padded), axis=1)[0]
print("Predicted Emotion:", label_names[pred_idx])
```

## Run Locally
```bash
pip install numpy pandas matplotlib seaborn scikit-learn datasets tensorflow keras
jupyter notebook Code/main.ipynb
```

## Tech Stack
- **Deep Learning:** TensorFlow (`2.21.0`), Keras (`3.15.1`)
- **Data & Visualization:** `datasets`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`
