import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, Embedding, GlobalAveragePooling1D, Dense, Dropout, concatenate
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

# Seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Sample dataset (replace with your actual dataset)
emails = [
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
labels = [1, 0, 1, 0, 1, 1, 0, 1, 0, 1]  # 1: spam, 0: not spam

# Preprocessing
# 1. Tokenization using Keras Tokenizer
tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(emails)
word_index = tokenizer.word_index

# Convert texts to sequences
sequences = tokenizer.texts_to_sequences(emails)
max_length = max(len(seq) for seq in sequences)
padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post')

# 2. Bag of Words using scikit-learn
bow_vectorizer = CountVectorizer()
bow_features = bow_vectorizer.fit_transform(emails).toarray()

# Scale Bag of Words features
scaler = StandardScaler()
scaled_bow_features = scaler.fit_transform(bow_features)

# Split the dataset into training and testing sets
X_train_seq, X_test_seq, X_train_bow, X_test_bow, y_train, y_test = train_test_split(
    padded_sequences, scaled_bow_features, labels,
    test_size=0.2,
    random_state=42
)

# Convert to TensorFlow tensors explicitly
X_train_seq_tensor = tf.convert_to_tensor(X_train_seq, dtype=tf.int32)
X_test_seq_tensor = tf.convert_to_tensor(X_test_seq, dtype=tf.int32)
X_train_bow_tensor = tf.convert_to_tensor(X_train_bow, dtype=tf.float32)
X_test_bow_tensor = tf.convert_to_tensor(X_test_bow, dtype=tf.float32)
y_train_tensor = tf.convert_to_tensor(y_train, dtype=tf.float32)
y_test_tensor = tf.convert_to_tensor(y_test, dtype=tf.float32)

# Model Architecture
vocab_size = len(word_index) + 1
embedding_dim = 16
bow_feature_size = scaled_bow_features.shape[1]

# Input layers for sequence and bag of words
seq_input = Input(shape=(max_length,), name='sequence_input', dtype=tf.int32)
bow_input = Input(shape=(bow_feature_size,), name='bow_input', dtype=tf.float32)

# Sequence processing branch
embedding = Embedding(vocab_size, embedding_dim, input_length=max_length)(seq_input)
seq_features = GlobalAveragePooling1D()(embedding)

# Combine sequence and bag of words features
combined = concatenate([seq_features, bow_input])

# Classification layers
x = Dense(64, activation='relu')(combined)
x = Dropout(0.5)(x)
x = Dense(32, activation='relu')(x)
x = Dropout(0.4)(x)
output = Dense(1, activation='sigmoid')(x)

# Create the model
model = Model(inputs=[seq_input, bow_input], outputs=output)

# Compile the model
model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# Print model summary
model.summary()

# Train the model
history = model.fit(
    x=[X_train_seq_tensor, X_train_bow_tensor],
    y=y_train_tensor,
    epochs=20,
    validation_data=([X_test_seq_tensor, X_test_bow_tensor], y_test_tensor),
    verbose=1
)

# Evaluate the model
loss, accuracy = model.evaluate([X_test_seq_tensor, X_test_bow_tensor], y_test_tensor)
print(f'\nTest Accuracy: {accuracy*100:.2f}%')

# Prediction function
def predict_spam(emails):
    # Preprocess input
    new_sequences = tokenizer.texts_to_sequences(emails)
    new_padded_sequences = pad_sequences(new_sequences, padding='post', maxlen=max_length)

    # Transform BoW features
    new_bow_features = bow_vectorizer.transform(emails).toarray()
    new_scaled_bow_features = scaler.transform(new_bow_features)

    # Convert to tensors
    new_seq_tensor = tf.convert_to_tensor(new_padded_sequences, dtype=tf.int32)
    new_bow_tensor = tf.convert_to_tensor(new_scaled_bow_features, dtype=tf.float32)

    # Predict
    predictions = model.predict([new_seq_tensor, new_bow_tensor])

    # Print results
    for i, email in enumerate(emails):
        print(f'Email: {email}')
        print(f'Spam Probability: {predictions[i][0]:.2f}')
        print(f'Classification: {"SPAM" if predictions[i][0] > 0.5 else "NOT SPAM"}\n')

# Test with new emails
new_emails = [
    "Congratulations! You've been selected for a free cruise.",
    "Can we meet tomorrow to discuss the project?"
]

# Make predictions
predict_spam(new_emails)

# Optional: Plot training history
import matplotlib.pyplot as plt

plt.figure(figsize=(12,4))

# Plot training & validation accuracy values
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

# Plot training & validation loss values
plt.subplot(1,2,2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.show()
