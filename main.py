"""
SpamEmailDetector - main.py
============================
Hybrid spam detection model combining:
  - Deep learning (Keras Embedding + GlobalAveragePooling)
  - Traditional NLP (Bag-of-Words via CountVectorizer)

Author: Ayan
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, GlobalAveragePooling1D,
    Dense, Dropout, concatenate
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

# ─── Reproducibility ────────────────────────────────────────────────────────
np.random.seed(42)
tf.random.set_seed(42)


# ─── Sample Dataset ─────────────────────────────────────────────────────────
# Replace this with a real labeled dataset for production use.
# 1 = spam, 0 = not spam
EMAILS = [
    "Congratulations! You've won a $1,000 Walmart gift card. Go to http://bit.ly/123456 to claim now.",
    "Hi, can we reschedule our meeting to tomorrow?",
    "Get cheap meds online now at http://cheapmeds.com",
    "Hey, are you coming to the party tonight?",
    "Save big on your next purchase at our store",
    "Don't miss out on this opportunity to make money fast!",
    "Looking forward to our meeting next week.",
    "Limited time offer: Get 50% off your next purchase",
    "Can you review the attached document before our meeting?",
    "Congratulations, you have been selected for a special offer."
]
LABELS = [1, 0, 1, 0, 1, 1, 0, 1, 0, 1]


# ─── Preprocessing ──────────────────────────────────────────────────────────

def build_sequence_features(emails):
    """
    Tokenize emails and convert to padded integer sequences.

    Returns:
        padded_sequences: numpy array of shape (n_emails, max_length)
        tokenizer: fitted Keras Tokenizer
        max_length: length used for padding
    """
    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(emails)

    sequences = tokenizer.texts_to_sequences(emails)
    max_length = max(len(seq) for seq in sequences)
    padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post')

    return padded_sequences, tokenizer, max_length


def build_bow_features(emails):
    """
    Compute scaled Bag-of-Words features using CountVectorizer.

    Returns:
        scaled_features: numpy array of shape (n_emails, vocab_size)
        vectorizer: fitted CountVectorizer
        scaler: fitted StandardScaler
    """
    vectorizer = CountVectorizer()
    bow_features = vectorizer.fit_transform(emails).toarray()

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(bow_features)

    return scaled_features, vectorizer, scaler


# ─── Model ──────────────────────────────────────────────────────────────────

def build_model(vocab_size, embedding_dim, max_length, bow_feature_size):
    """
    Build a hybrid dual-input neural network:
      - Branch 1: Embedding + GlobalAveragePooling on token sequences
      - Branch 2: Direct Bag-of-Words scaled features
      - Combined: Dense layers with Dropout → Sigmoid output

    Args:
        vocab_size (int): Size of the tokenizer vocabulary
        embedding_dim (int): Dimension of embedding vectors
        max_length (int): Padded sequence length
        bow_feature_size (int): Number of BoW features

    Returns:
        model: compiled Keras Model
    """
    # Sequence input branch
    seq_input = Input(shape=(max_length,), name='sequence_input', dtype=tf.int32)
    embedding = Embedding(vocab_size, embedding_dim, input_length=max_length)(seq_input)
    seq_features = GlobalAveragePooling1D()(embedding)

    # Bag-of-Words input branch
    bow_input = Input(shape=(bow_feature_size,), name='bow_input', dtype=tf.float32)

    # Combine both feature branches
    combined = concatenate([seq_features, bow_input])

    # Classification head
    x = Dense(64, activation='relu')(combined)
    x = Dropout(0.5)(x)
    x = Dense(32, activation='relu')(x)
    x = Dropout(0.4)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=[seq_input, bow_input], outputs=output)
    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model


# ─── Training ───────────────────────────────────────────────────────────────

def train_model(model, X_seq, X_bow, y, epochs=20, test_size=0.2):
    """
    Split data, convert to tensors, and train the model.

    Returns:
        history: Keras training history
        test data tensors for evaluation
    """
    X_train_seq, X_test_seq, X_train_bow, X_test_bow, y_train, y_test = train_test_split(
        X_seq, X_bow, y, test_size=test_size, random_state=42
    )

    # Convert to TensorFlow tensors
    X_train_seq_t = tf.convert_to_tensor(X_train_seq, dtype=tf.int32)
    X_test_seq_t  = tf.convert_to_tensor(X_test_seq,  dtype=tf.int32)
    X_train_bow_t = tf.convert_to_tensor(X_train_bow, dtype=tf.float32)
    X_test_bow_t  = tf.convert_to_tensor(X_test_bow,  dtype=tf.float32)
    y_train_t     = tf.convert_to_tensor(y_train,      dtype=tf.float32)
    y_test_t      = tf.convert_to_tensor(y_test,       dtype=tf.float32)

    history = model.fit(
        x=[X_train_seq_t, X_train_bow_t],
        y=y_train_t,
        epochs=epochs,
        validation_data=([X_test_seq_t, X_test_bow_t], y_test_t),
        verbose=1
    )

    return history, X_test_seq_t, X_test_bow_t, y_test_t


# ─── Evaluation ─────────────────────────────────────────────────────────────

def evaluate_model(model, X_test_seq, X_test_bow, y_test):
    """Print test loss and accuracy."""
    loss, accuracy = model.evaluate([X_test_seq, X_test_bow], y_test, verbose=0)
    print(f"\nTest Loss:     {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")


# ─── Prediction ─────────────────────────────────────────────────────────────

def predict_spam(emails, model, tokenizer, max_length, bow_vectorizer, bow_scaler):
    """
    Classify a list of email strings as spam or not spam.

    Args:
        emails (list[str]): Emails to classify
        model: trained Keras model
        tokenizer: fitted Keras Tokenizer
        max_length (int): sequence padding length
        bow_vectorizer: fitted CountVectorizer
        bow_scaler: fitted StandardScaler

    Prints classification result and spam probability for each email.
    """
    # Sequence features
    new_sequences = tokenizer.texts_to_sequences(emails)
    new_padded = pad_sequences(new_sequences, padding='post', maxlen=max_length)

    # BoW features
    new_bow = bow_vectorizer.transform(emails).toarray()
    new_bow_scaled = bow_scaler.transform(new_bow)

    # Convert to tensors
    seq_tensor = tf.convert_to_tensor(new_padded, dtype=tf.int32)
    bow_tensor = tf.convert_to_tensor(new_bow_scaled, dtype=tf.float32)

    # Predict
    predictions = model.predict([seq_tensor, bow_tensor], verbose=0)

    print("\n── Prediction Results ──────────────────────────────")
    for i, email in enumerate(emails):
        prob = predictions[i][0]
        label = "SPAM" if prob > 0.5 else "NOT SPAM"
        print(f"Email      : {email}")
        print(f"Probability: {prob:.2f}")
        print(f"Result     : {label}\n")


# ─── Visualization ──────────────────────────────────────────────────────────

def plot_training_history(history):
    """Plot accuracy and loss curves from training history."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend(loc='upper left')

    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend(loc='upper left')

    plt.tight_layout()
    plt.show()


# ─── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Preprocess data
    padded_sequences, tokenizer, max_length = build_sequence_features(EMAILS)
    scaled_bow, bow_vectorizer, bow_scaler = build_bow_features(EMAILS)

    # 2. Build model
    vocab_size = len(tokenizer.word_index) + 1
    embedding_dim = 16
    bow_feature_size = scaled_bow.shape[1]

    model = build_model(vocab_size, embedding_dim, max_length, bow_feature_size)
    model.summary()

    # 3. Train
    history, X_test_seq, X_test_bow, y_test = train_model(
        model, padded_sequences, scaled_bow, LABELS, epochs=20
    )

    # 4. Evaluate
    evaluate_model(model, X_test_seq, X_test_bow, y_test)

    # 5. Predict new emails
    new_emails = [
        "Congratulations! You've been selected for a free cruise.",
        "Can we meet tomorrow to discuss the project?"
    ]
    predict_spam(new_emails, model, tokenizer, max_length, bow_vectorizer, bow_scaler)

    # 6. Visualize training
    plot_training_history(history)
