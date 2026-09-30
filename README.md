# 🔎 Causal Rationale Extraction System

A **Hybrid Retrieval-Augmented Generation (RAG) Architecture** designed to perform root-cause analysis on large-scale conversational data. 

Built to analyze 19,621 call center transcripts, this system identifies the underlying drivers of business outcomes (like escalations, refunds, and churn) by mathematically proving trends and backing them up with exact human quotes.

---

## 🛑 The Problem: The "Anecdote Trap"
Standard RAG systems suffer from the **Anecdote Fallacy**. If a standard AI searches for "complaints" and finds three transcripts about a dirty towel, it might falsely conclude that dirty towels cause 100% of company-wide churn. It cannot distinguish between an isolated fluke and a systemic, statistical trend. Furthermore, our experiments showed that relying purely on Keyword Matching for labeling produced a **75% False-Positive Rate**.

## 💡 Our Solution: The Hybrid Brain
This project uses a **Dual-Layer Architecture** that forces the LLM to cross-reference two types of evidence before it is allowed to answer:
1. **Macro Evidence (The Math):** Global statistical proof calculated across all 19,000+ calls using Logistic Regression and Random Forest SHAP values.
2. **Micro Evidence (The Text):** Specific, localized dialogue turns retrieved using FAISS vector search.

If the math and the text don't agree, the AI doesn't make the claim. 

---

## ✨ Key Features & Uniqueness
* 📊 **Interactive ML Transparency:** The UI displays real-time AUC scores, Odds Ratios, and SHAP values alongside the chat.
* 🧠 **Smart Transcript Deduplication:** Custom algorithmic filtering ensures the LLM reads evidence from *distinct* customers, preventing it from reading 4 identical overlapping chunks of the exact same call.
* 🔄 **Conversational Memory:** The system automatically rewrites ambiguous follow-up questions (e.g., resolving pronouns) before searching the vector database to maintain perfect context.
* 🛡️ **Anti-Hallucination Guardrails:** If asked an irrelevant question, the system actively suppresses irrelevant vector matches and gracefully declines to answer. It also cross-verifies all LLM citations against the actual retrieved FAISS IDs.

---

## 📂 Directory Structure & File Guide

### 1. Data Preparation & Ground Truth
* **`explore_data.py`**: Explores the raw 19k+ JSON transcripts programmatically without crashing memory.
* **`keyword_rules.py` & `keyword_labeling.py`**: Generates baseline classifications (escalation/refund/churn) using Regex and heuristic rules.
* **`llm_verify_labels.py`**: Uses an LLM to verify keyword labels, filtering out false positives (e.g., separating general anger from an actual manager escalation). Outputs to `llm_verified_labels.jsonl`.
* **`compare_keyword_vs_llm.py`**: Calculates the precision drift between basic keywords and AI logic.

### 2. The Macro Pipeline (Statistical Extraction)
* **`feature_extractor.py`**: Converts raw text into a mathematical matrix (calculating sentiment slopes, turn ratios, and silence counts). Outputs `features.jsonl`.
* **`pattern_mining.py`**: Trains ML models on the extracted features to find global correlations. Outputs exact predictors to `data/global_insights.json`.

### 3. The Micro Pipeline (Semantic Vector Indexing)
* **`chunk_transcripts.py`**: Slices transcripts into overlapping sliding windows (window=4, stride=2) to preserve context. Outputs `chunks.jsonl` and `chunk_metadata.json`.
* **`build_vector_index.py`**: Uses `all-MiniLM-L6-v2` Sentence Transformers to turn text into dense vectors, storing them in a high-speed `faiss.index`.

### 4. The Query Engine & Streamlit UI
* **`rag_query.py`**: The stateless engine that handles embedding, FAISS search, deduplication, and JSON-enforced Groq LLM prompting.
* **`conversational_query.py`**: The stateful engine that reads/writes chat history to `sessions/demo.json` for query rewriting.
* **`app.py`**: The enterprise-grade Streamlit web dashboard.

---

## 🚀 Step-by-Step Guide to Run the Project

### Step 1: Environment Setup
Clone the repository and set up your Python virtual environment.
```powershell
git clone [https://github.com/YourUsername/causal-rationale-engine.git](https://github.com/YourUsername/causal-rationale-engine.git)
cd causal-rationale-engine

# Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
