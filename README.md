# SpamEmailDetector
📧 Spam Detection with Hybrid Deep Learning (Keras + Scikit-learn)

This project demonstrates a hybrid spam detection model using Keras and Scikit-learn. It combines deep learning with word embeddings and traditional Bag-of-Words (BoW) features for enhanced performance.

🚀 Features

- Dual input: Sequence-based (Embedding) + Bag-of-Words
- Text preprocessing with Tokenizer and CountVectorizer
- Neural network architecture combining both feature types
- Prediction function for new/unseen emails
- Training history visualization with matplotlib

📂 Project Structure

.
├── spam_detector.py      # Main training and evaluation script
├── README.txt            # Project documentation
└── requirements.txt      # Python dependencies (optional)

🧠 Model Architecture

- Sequence Input: Tokenized email sequences → Embedding Layer → GlobalAveragePooling
- BoW Input: Scaled BoW features
- Concatenation Layer
- Dense Layers with ReLU + Dropout
- Sigmoid Output for binary classification

🛠️ Technologies Used

- Python 3.x
- TensorFlow / Keras
- Scikit-learn
- NumPy / Pandas
- Matplotlib

📦 Installation

1. Clone this repository:

    git clone https://github.com/your-username/spam-detector-keras-bow.git
    cd spam-detector-keras-bow

2. (Optional) Create a virtual environment:

    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate

3. Install dependencies:

    pip install -r requirements.txt

📊 Training the Model

Run the main script:

    python spam_detector.py

- Trains the model on a sample dataset (replace with your actual data).
- Outputs training metrics and evaluation accuracy.
- Shows plots for accuracy and loss.

🔍 Predicting New Emails

The model includes a predict_spam(emails) function to classify new emails:

    new_emails = [
        "Congratulations! You've been selected for a free cruise.",
        "Can we meet tomorrow to discuss the project?"
    ]

    predict_spam(new_emails)

Output Example:

    Email: Congratulations! You've been selected for a free cruise.
    Spam Probability: 0.92
    Classification: SPAM

    Email: Can we meet tomorrow to discuss the project?
    Spam Probability: 0.08
    Classification: NOT SPAM

📈 Sample Results

| Metric         | Value        |
|----------------|--------------|
| Test Accuracy  | ~90% (sample)|
| Epochs         | 20           |
| Spam Detection | Binary Output|

📌 Notes

- This code uses a small sample dataset for demonstration purposes.
- For production, replace with a larger labeled dataset and consider using advanced NLP techniques (TF-IDF, transformers, etc.).

🧾 License

This project is open-source under the MIT License.

🤝 Contributing

Pull requests and suggestions are welcome! Feel free to open an issue for discussion or feature requests.

👨‍💻 Author - Ayan
Tech enthusiast with a passion for AI, cybersecurity, and robotics.
