#!/usr/bin/env python3
"""
Cambodia Tourism Chatbot - Model Training Script
Run this to generate model.h5, tokenizer.pkl, and config.pkl
"""

import numpy as np
import pickle
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

print(f"TensorFlow version: {tf.__version__}")

# ============================================================
# 1. LOAD DATASET
# ============================================================
with open('cambodia_tourism_data.pkl', 'rb') as f:
    cambodia_qa = pickle.load(f)

questions = [qa[0] for qa in cambodia_qa]
answers = [qa[1] for qa in cambodia_qa]

print(f"Loaded {len(questions)} Q&A pairs")

# ============================================================
# 2. HYPERPARAMETERS
# ============================================================
VOCAB_SIZE = 1000
MAX_LEN = 20
EMBEDDING_DIM = 64
RNN_UNITS = 128

# ============================================================
# 3. PREPROCESSING
# ============================================================
# Create unique answer labels (preserve order)
unique_answers = list(dict.fromkeys(answers))
answer_to_idx = {ans: idx for idx, ans in enumerate(unique_answers)}
idx_to_answer = {idx: ans for ans, idx in answer_to_idx.items()}

labels = [answer_to_idx[ans] for ans in answers]
num_classes = len(unique_answers)

print(f"Unique answer classes: {num_classes}")

# Tokenize questions
tokenizer = Tokenizer(
    num_words=VOCAB_SIZE,
    oov_token="<OOV>",
    filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~'
)
tokenizer.fit_on_texts(questions)

sequences = tokenizer.texts_to_sequences(questions)
padded_sequences = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')

print(f"Vocabulary size: {len(tokenizer.word_index)}")

# ============================================================
# 4. TRAIN-VALIDATION SPLIT
# ============================================================
X = np.array(padded_sequences)
y = np.array(labels)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)} | Validation: {len(X_val)}")

# ============================================================
# 5. BUILD SimpleRNN MODEL
# ============================================================
model = Sequential([
    Embedding(input_dim=VOCAB_SIZE, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
    SimpleRNN(RNN_UNITS, activation='tanh', return_sequences=False),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# 6. TRAIN
# ============================================================
early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=200,
    batch_size=8,
    callbacks=[early_stop],
    verbose=1
)

print(f"\nTraining stopped at epoch: {len(history.history['loss'])}")

# ============================================================
# 7. EVALUATE
# ============================================================
loss, accuracy = model.evaluate(X, y, verbose=0)
print(f"\nOverall Accuracy: {accuracy:.4f}")
print(f"Overall Loss: {loss:.4f}")

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history['loss'], label='Train Loss')
axes[0].plot(history.history['val_loss'], label='Val Loss')
axes[0].set_title('Model Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['accuracy'], label='Train Accuracy')
axes[1].plot(history.history['val_accuracy'], label='Val Accuracy')
axes[1].set_title('Model Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
print("Training history plot saved to training_history.png")

# ============================================================
# 8. SAVE ARTIFACTS
# ============================================================
model.save('model.h5')
print("Model saved to model.h5")

with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
print("Tokenizer saved to tokenizer.pkl")

config = {
    'max_len': MAX_LEN,
    'vocab_size': VOCAB_SIZE,
    'embedding_dim': EMBEDDING_DIM,
    'rnn_units': RNN_UNITS,
    'num_classes': num_classes
}

with open('config.pkl', 'wb') as f:
    pickle.dump({
        'config': config,
        'answer_to_idx': answer_to_idx,
        'idx_to_answer': idx_to_answer,
        'unique_answers': unique_answers
    }, f)
print("Config saved to config.pkl")

with open('config.json', 'w', encoding='utf-8') as f:
    json.dump({
        'config': config,
        'num_questions': len(questions),
        'num_unique_answers': num_classes,
        'training_accuracy': float(accuracy),
        'training_loss': float(loss),
        'epochs_trained': len(history.history['loss'])
    }, f, indent=2)
print("Config saved to config.json")

# ============================================================
# 9. QUICK TEST
# ============================================================
def predict_answer(question):
    seq = tokenizer.texts_to_sequences([question])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    pred = model.predict(padded, verbose=0)
    idx = np.argmax(pred)
    confidence = float(np.max(pred))
    return idx_to_answer[idx], confidence

print("\n" + "="*60)
print("QUICK TESTS")
print("="*60)
for q in ["Where is Angkor Wat?", "What food should I try?", "Is Cambodia safe?"]:
    ans, conf = predict_answer(q)
    print(f"Q: {q}")
    print(f"A: {ans[:100]}...")
    print(f"Confidence: {conf:.4f}\n")

print("\nAll done! You can now run: streamlit run app.py")
