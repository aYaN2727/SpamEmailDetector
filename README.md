# SpamEmailDetector
📧 Spam Detection with Hybrid Deep Learning (Keras + Scikit-learn)

This project demonstrates a hybrid spam detection model using Keras and Scikit-learn. It combines deep learning with word embeddings and traditional Bag-of-Words (BoW) features for enhanced classification performance.

---

## 🚀 Features

- Dual input architecture: Sequence-based (Embedding) + Bag-of-Words
- Text preprocessing with Keras `Tokenizer` and Scikit-learn `CountVectorizer`
- Neural network combining both feature types via concatenation
- `predict_spam()` function for classifying new/unseen emails
- Training history visualization with Matplotlib

---

## 📂 Project Structure

```
.
├── main.py            # Main training, evaluation, and prediction script
├── README.md          # Project documentation
├── requirements.txt   # Python dependencies
└── .gitignore         # Files and folders to exclude from version control
```

---

## 🧠 Model Architecture

```
Sequence Input ──► Embedding ──► GlobalAveragePooling1D ──┐
                                                           ├──► Concatenate ──► Dense(64) ──► Dropout ──► Dense(32) ──► Dropout ──► Sigmoid Output
BoW Input ──────────────────────────────────────────────────┘
```

- **Sequence Branch**: Tokenized email sequences → Embedding Layer → GlobalAveragePooling1D
- **BoW Branch**: Scaled Bag-of-Words features (CountVectorizer + StandardScaler)
- **Combined**: Concatenated → Dense layers with ReLU activations + Dropout → Sigmoid binary output

---

## 🛠️ Technologies Used

- Python 3.x
- TensorFlow / Keras
- Scikit-learn
- NumPy / Pandas
- Matplotlib

---

## 📦 Installation

1. Clone this repository:

```bash
git clone https://github.com/your-username/SpamEmailDetector.git
cd SpamEmailDetector
```

2. (Optional) Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate       # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 📊 Training the Model

Run the main script:

```bash
python main.py
```

This will:
- Preprocess and tokenize the sample email dataset
- Build and compile the hybrid neural network
- Train for 20 epochs with validation
- Evaluate on the test set and print accuracy
- Display accuracy and loss plots

---

## 🔍 Predicting New Emails

The `predict_spam(emails)` function classifies new emails after training:

```python
new_emails = [
    "Congratulations! You've been selected for a free cruise.",
    "Can we meet tomorrow to discuss the project?"
]

predict_spam(new_emails)
```

**Output Example:**

```
Email: Congratulations! You've been selected for a free cruise.
Spam Probability: 0.92
Classification: SPAM

Email: Can we meet tomorrow to discuss the project?
Spam Probability: 0.08
Classification: NOT SPAM
```

---

## 📈 Sample Results

| Metric         | Value         |
|----------------|---------------|
| Test Accuracy  | ~90% (sample) |
| Epochs         | 20            |
| Output Type    | Binary (Spam / Not Spam) |

---

## 📌 Notes

- This project uses a **small hardcoded dataset** for demonstration purposes.
- For real-world use, replace with a larger labeled dataset (e.g., [SpamAssassin](https://spamassassin.apache.org/old/publiccorpus/) or [Enron Spam Dataset](http://www.aueb.gr/users/ion/data/enron-spam/)).
- Consider advanced NLP techniques like TF-IDF weighting or transformer-based models (e.g., BERT) for production use.

---

## 🧾 License

This project is open-source under the [MIT License](LICENSE).

---

## 🤝 Contributing

Pull requests and suggestions are welcome! Feel free to open an issue for discussion or feature requests.

---

## 👨‍💻 Author — Ayan

Tech enthusiast with a passion for AI, cybersecurity, and robotics.
