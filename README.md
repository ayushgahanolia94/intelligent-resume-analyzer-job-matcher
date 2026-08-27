# 🎯 AI-Powered Resume–Job Matcher

> An end-to-end NLP portfolio project that uses **Sentence Transformers** and **Cosine Similarity** to semantically match a resume against a job description — with skills gap analysis and improvement suggestions.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=flat-square&logo=streamlit)
![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-2.7%2B-orange?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

| Feature | Description |
|---|---|
| 📄 PDF Resume Upload | Extracts text from any PDF resume using PyPDF2 |
| 🧠 Semantic Embeddings | Encodes resume & JD into 384-dim vectors via `all-MiniLM-L6-v2` |
| 📐 Cosine Similarity | Measures semantic closeness between the two documents |
| 🎯 Composite Match Score | 70% semantic + 30% skill coverage weighted score |
| 🔍 Skill Extraction | Identifies 300+ technical & soft skills from both texts |
| ✅ Matching Skills | Shows skills present in both resume and job description |
| ❌ Missing Skills | Highlights required skills absent from your resume |
| 💡 AI Suggestions | 9 categories of actionable resume improvement advice |
| 📊 Score Breakdown | Visual progress bars for semantic & skill sub-scores |
| 🎨 Modern Dark UI | Professional Streamlit interface with glassmorphism design |

---

## 🧠 ML Concepts Demonstrated

- **Natural Language Processing (NLP)** — text extraction, cleaning, keyword matching
- **Transformer Architecture** — using a pre-trained `all-MiniLM-L6-v2` model
- **Sentence Embeddings** — mapping variable-length text to fixed-size dense vectors
- **Semantic Similarity** — understanding meaning beyond exact keyword overlap
- **Cosine Similarity** — geometric measure of vector alignment in embedding space
- **Skill Graph Analysis** — set-based gap analysis between resume and JD

---

## 📁 Project Structure

```
resume-job-matcher/
│
├── app.py                  # Main Streamlit application
│
├── utils/
│   ├── __init__.py
│   ├── pdf_parser.py       # PDF text extraction & cleaning (PyPDF2)
│   ├── embeddings.py       # Sentence Transformer model loading & encoding
│   ├── skill_extractor.py  # 300+ skill keyword database & extraction logic
│   └── matcher.py          # Cosine similarity, scoring, suggestions engine
│
├── requirements.txt        # All Python dependencies
└── README.md               # This file
```

---

## 🚀 Local Setup

### Prerequisites
- Python 3.10 or higher
- pip

### Step 1 — Clone the repository

```bash
git clone https://github.com/ayushgahanolia94/intelligent-resume-analyzer-job-matcher.git
cd intelligent-resume-analyzer-job-matcher
```

### Step 2 — Create a virtual environment (recommended)

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** First install downloads PyTorch (~700MB) and the transformer model (~25MB). Subsequent runs use the local cache.

### Step 4 — Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub (make sure all files are committed)
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
3. Click **New app**
4. Select your repository, branch (`main`), and set **Main file path** to `app.py`
5. Click **Deploy** — Streamlit Cloud installs `requirements.txt` automatically

> **Tip:** The `all-MiniLM-L6-v2` model is downloaded from Hugging Face on first cold start (~25MB). It is then cached for the session via `@st.cache_resource`.

---

## 🔬 How the Scoring Works

```
Overall Score = (0.70 × Semantic Similarity) + (0.30 × Skill Coverage)
```

| Component | Method | Weight |
|---|---|---|
| **Semantic Similarity** | Cosine similarity between two 384-dim sentence embeddings | 70% |
| **Skill Coverage** | `len(matching_skills) / len(job_skills)` | 30% |

### Score Interpretation

| Range | Label | Meaning |
|---|---|---|
| 80–100% | 🟢 Excellent Match | Strong fit — tailor cover letter |
| 65–79% | 🔵 Good Match | Solid alignment with minor gaps |
| 50–64% | 🟡 Partial Match | Some overlap — upskill before applying |
| 35–49% | 🔴 Weak Match | Significant gaps detected |
| 0–34% | ⚫ Poor Match | Different domain — major rework needed |

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `streamlit` | ≥1.32 | Web UI framework |
| `sentence-transformers` | ≥2.7 | Pre-trained NLP model loading & inference |
| `scikit-learn` | ≥1.4 | `cosine_similarity` computation |
| `PyPDF2` | ≥3.0 | PDF text extraction |
| `torch` | ≥2.2 | PyTorch backend for transformers |
| `transformers` | ≥4.38 | Hugging Face tokenizers & model hub |
| `numpy` | ≥1.26 | Numerical array operations |
| `pandas` | ≥2.2 | Data manipulation utilities |

---

## 📸 App Walkthrough

1. **Upload** your PDF resume using the drag-and-drop uploader
2. **Paste** the target job description into the text area
3. **Click** "Analyze Match"
4. **View** your overall match score and component breakdown
5. **Check** the Matching Skills and Skills to Acquire sections
6. **Read** the prioritised improvement suggestions

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first to discuss what you'd like to change.

---

## 📄 License

MIT — free to use for personal, academic, and portfolio purposes.

---

## 👤 Author

Built as a portfolio project for the **Amazon ML Summer School** application.  
Demonstrates practical NLP, transformer models, and full-stack ML deployment skills.
