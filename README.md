# 🚀 AI Task Intelligence System  
### _Agents Intensive – Capstone Project_  
**Task Classification • Task Optimization • Productivity Recommendations (RAG + FAISS)**  

This project is a complete AI-powered task assistant that understands, improves, and augments user tasks using modern NLP techniques.  
The system contains **three major ML components**:

- ✔ **Task Classifier** (DistilBERT fine-tuned)
- ✔ **Task Optimizer** (deterministic, no hallucinations)
- ✔ **Task Recommendation Engine** (RAG using MiniLM + FAISS)

Everything is provided through a clean **FastAPI backend**, making the project fully deployable, reproducible, and production-ready.

---

# 🧠 1. Overview

This AI system improves productivity by performing:

### 🔹 Task Classification  
Predicts whether a task is: `work`, `study`, `personal`, `fitness`, or `errand`.

### 🔹 Task Optimization  
Turns messy user tasks into clear, short, actionable instructions.

### 🔹 Task Recommendations (RAG)  
Suggests relevant productivity tips based on semantic meaning using:
- Sentence-transformer embeddings
- FAISS vector store
- Metadata search

---

# ⚙️ 2. Features

## ✔ Task Classifier  
Model: `DistilBERTForSequenceClassification`  
Training data: `data/tasks.csv`  
Output: label + probabilities  

Example:
```json
{
  "status": "ok",
  "result": {
    "label": "work",
    "probs": [...]
  }
}
```

---

## ✔ Task Optimizer (Zero-Hallucination Engine)  
Unlike LLMs, this optimizer is deterministic and **never invents information**.  
Useful for real applications + reproducibility.

Example:
```
Input:  "Complete backend"
Output: "Complete backend"
```

---

## ✔ Task Recommendations (RAG)  
Uses:
- Embedding model → `all-MiniLM-L6-v2`
- FAISS → L2 index
- Metadata → IDs + texts
- Dataset → productivity_tips.csv

Example:
```json
{
  "status": "ok",
  "recommendations": [
    {
      "id": 1,
      "text": "Start with your hardest task to gain momentum...",
      "score": 1.61
    }
  ]
}
```

---

# 📁 3. Project Structure

```
ai_task_assistant/
│
├── data/
│   ├── tasks.csv
│   └── productivity_tips.csv
│
├── models/
│   ├── classifier/
│   └── vector_store/
│
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── routes/
│   │       ├── classify_route.py
│   │       ├── optimize_route.py
│   │       └── recommend_route.py
│   │
│   ├── inference/
│   │   ├── load_models.py
│   │   ├── classify.py
│   │   ├── generate.py
│   │   └── recommend.py
│   │
│   └── model_training/
│       ├── classifier_train.py
│       └── build_vector_store.py
│
└── requirements.txt
```

---

# 🔧 4. Setup & Installation

### 1️⃣ Create virtual environment
```bash
python -m venv venv
```

### 2️⃣ Activate  
Windows:
```bash
venv\Scripts\activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

---

# 🧪 5. Train the Models

### Train classifier
```bash
python src/model_training/classifier_train.py
```

### Build FAISS store
```bash
python src/model_training/build_vector_store.py \
  --data_path data/productivity_tips.csv \
  --output_dir models/vector_store
```

---

# ▶️ 6. Run the API Server

```bash
uvicorn src.api.main:app --reload
```

Open API docs:
```
http://127.0.0.1:8000/docs
```

---

# 📡 7. API Endpoints

### 🔹 POST `/classify`
Classifies user input into 1 of 5 categories.

### 🔹 POST `/optimize`
Cleans task → no hallucinations, no randomness.

### 🔹 POST `/recommend`
Returns top-K productivity tips using FAISS semantic search.

---

# 💻 8. Example Usage

### Classify
```json
POST /classify
{
  "task": "Finish backend API"
}
```

### Optimize
```json
POST /optimize
{
  "task": "Go for a run"
}
```

### Recommend
```json
POST /recommend
{
  "task": "Complete backend"
}
```

---

# 🧩 9. Design Decisions

- **DistilBERT** → lightweight, accurate  
- **Deterministic optimizer** → reproducibility  
- **FAISS** → fast vector search  
- **MiniLM embeddings** → dense & efficient  
- **FastAPI** → clean & async-ready architecture  

---

# 📈 10. Future Improvements

- Add multi-label classification  
- Expand tip dataset  
- Add user-specific memory  
- Build frontend dashboard  
- Deploy on cloud (Render / AWS / Railway)

---

# 👤 11. Author

**Ujjwal Ruhal**  
B.Sc Computer Science (2025)  
Backend & AI Developer  
- GitHub: https://github.com/Ujjwal-Ruhal  
- LinkedIn: https://linkedin.com/in/ujjwal-ruhal-55ba52187  

---

# 🏁 12. Conclusion

This project delivers a complete, modular, and production-ready  
**AI Task Intelligence System**  
combining classification, optimization, and recommendations using modern NLP + RAG.

It's fully reproducible, lightweight, and ready for evaluation or deployment.

