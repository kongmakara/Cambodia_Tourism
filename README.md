# 🇰🇭 Cambodia Tourism Chatbot Assistant

An end-to-end AI chatbot system built with **SimpleRNN** that answers tourism-related questions about Cambodia. This project includes model training, evaluation, and a Streamlit web application.

---

## 📁 Project Structure

```
project/
│
├── app.py                          # Streamlit chatbot application
├── train.ipynb                     # Jupyter notebook for training
├── train.py                        # Standalone Python training script
├── prediction.ipynb                # Testing & error analysis notebook
├── cambodia_tourism_data.pkl       # Q&A dataset (45 pairs)
├── model.h5                        # Trained SimpleRNN model (generated)
├── tokenizer.pkl                   # Keras Tokenizer (generated)
├── config.pkl                      # Model config & mappings (generated)
├── config.json                     # Human-readable config summary
├── requirements.txt                # Python dependencies
├── packages.txt                    # System deps for Streamlit Cloud
├── .gitignore                      # Git ignore rules
├── .streamlit/
│   └── config.toml                 # Streamlit UI theme config
├── README.md                       # This file
├── REPORT.md                       # Project report template
└── DEPLOYMENT.md                   # Deployment instructions
```

---

## 🚀 Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the Model

**Option A - Notebook:**
```bash
jupyter notebook train.ipynb
```

**Option B - Script:**
```bash
python train.py
```

This generates: `model.h5`, `tokenizer.pkl`, `config.pkl`

### Step 3: Test & Analyze
```bash
jupyter notebook prediction.ipynb
```

### Step 4: Run the App
```bash
streamlit run app.py
```

---

## ☁️ Deploy to Streamlit Cloud

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed instructions.

Quick steps:
1. Push to GitHub (use Git LFS for `model.h5` if >100MB)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → Set file to `app.py` → Deploy

---

## 🧠 Model Architecture

| Layer | Type | Details |
|-------|------|---------|
| 1 | Embedding | vocab=1000, dim=64, maxlen=20 |
| 2 | **SimpleRNN** | 128 units, tanh |
| 3 | Dropout | 30% |
| 4 | Dense | 64 units, ReLU |
| 5 | Dropout | 20% |
| 6 | Dense | softmax (45 classes) |

**Approach:** Multi-class text classification — each unique answer is a class.

---

## 📊 Dataset Coverage (45 Q&A pairs)

- 🏛️ Angkor Wat & temples
- 🍜 Food & cuisine
- 🌤️ Weather & best time
- 🛡️ Safety & scams
- 🚗 Transport & logistics
- 💵 Currency & costs
- 🗣️ Language basics
- 🛂 Visas & docs
- 🙏 Culture & etiquette
- 🍻 Nightlife
- 🛍️ Shopping
- 🏨 Hotels
- 🏖️ Beaches & islands
- 📜 History & Khmer Rouge

---

## ⚠️ Known Limitations

1. **Paraphrasing** — different wordings may misclassify
2. **Out-of-domain** — non-tourism questions give random answers
3. **Limited context** — SimpleRNN has short memory
4. **Small data** — 45 examples; model memorizes more than generalizes
5. **No attention** — cannot focus on key words

---

## 📝 License

Educational project. Not for commercial use.
