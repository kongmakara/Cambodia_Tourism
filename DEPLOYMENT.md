# 🚀 Deployment Guide

## Option 1: Streamlit Cloud (Recommended)

### Step 1: Prepare Your Repo
```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/cambodia-chatbot.git
git push -u origin main
```

**Note:** If `model.h5` is larger than 100MB, use Git LFS:
```bash
git lfs track "*.h5"
git add .gitattributes
git add model.h5
git commit -m "Add model with LFS"
git push
```

### Step 2: Deploy
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **New app**
4. Select your repository
5. Set Main file path to: `app.py`
6. Click **Deploy**

Your app will be live at: `https://your-app-name.streamlit.app`

---

## Option 2: Local Deployment

```bash
# 1. Clone/download the project
cd project/

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (generates model.h5, tokenizer.pkl, config.pkl)
python train.py

# 5. Run the app
streamlit run app.py
```

Open your browser to: `http://localhost:8501`

---

## Option 3: Google Colab (Training Only)

1. Upload `train.ipynb` to [Google Colab](https://colab.research.google.com)
2. Upload `cambodia_tourism_data.pkl` to the Colab files panel
3. Run all cells
4. Download the generated `model.h5`, `tokenizer.pkl`, and `config.pkl`
5. Use these files locally or deploy to Streamlit Cloud

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'tensorflow'` | Run `pip install tensorflow` |
| `model.h5` not found | Run `train.py` or `train.ipynb` first |
| App crashes on Streamlit Cloud | Check that all `.pkl` and `.h5` files are committed |
| Out of memory during training | Reduce `RNN_UNITS` to 64 or `EMBEDDING_DIM` to 32 |
