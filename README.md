# 🔎 Causal Rationale Extraction System

A **Hybrid Retrieval-Augmented Generation (RAG) architecture** for analyzing large-scale conversational data and explaining business outcomes such as escalations, refunds, and churn.

The system analyzes **19,621 call-center transcripts** using two complementary evidence layers:

1. **Macro Evidence:** corpus-level statistical patterns extracted using Logistic Regression and Random Forest with SHAP.
2. **Micro Evidence:** specific dialogue spans retrieved from the conversation corpus using Sentence Transformers and FAISS.

The goal is to combine **global statistical patterns** with **specific conversational evidence** so that generated explanations are grounded in both quantitative analysis and actual dialogue.

---

## 🛑 The Problem: The "Anecdote Trap"

A standard RAG system can retrieve a few relevant-looking conversations and incorrectly treat them as representative of the entire corpus.

For example, if a search for "complaints" retrieves three conversations involving dirty towels, an LLM could incorrectly conclude that dirty towels are a major driver of company-wide churn.

Pure keyword-based labeling has a similar problem: a keyword can appear in a conversation without the corresponding business event actually occurring.

In our experiments, keyword-based labeling produced a high false-positive rate, motivating an additional **LLM-based verification stage** before downstream statistical analysis.

---

## 💡 Our Solution: A Hybrid Evidence Architecture

The system combines two complementary forms of evidence:

### 1. Macro Evidence — Global Statistical Patterns

Conversation-level behavioral features are extracted across the corpus, including:

* number of turns
* customer/agent turn ratios
* repeated customer turns
* question counts
* agent apology counts
* sentiment trajectory
* sentiment volatility
* sentiment slope
* other conversational-dynamics features

These features are analyzed using:

* **Logistic Regression** for interpretable signed relationships and odds ratios
* **Random Forest** for non-linear relationships
* **SHAP** for feature-importance analysis
* **5-fold cross-validation with ROC-AUC** for predictive evaluation

This layer answers questions such as:

> "Which conversational characteristics are associated with escalation across the corpus?"

### 2. Micro Evidence — Specific Dialogue Evidence

Individual conversations are divided into overlapping dialogue windows and converted into dense semantic embeddings using **Sentence Transformers**.

These embeddings are indexed using **FAISS** for semantic retrieval.

This layer answers questions such as:

> "Which specific conversation turns provide evidence for this explanation?"

The final system is designed to use both layers when generating explanations rather than relying only on isolated retrieved anecdotes.

---

## ✨ Key Features

### 📊 Statistical Transparency

The system can expose corpus-level analytical signals such as:

* ROC-AUC
* Logistic Regression coefficients
* Odds ratios
* Random Forest feature importance
* SHAP values

This allows the statistical layer to be inspected rather than treating it as a black box.

### 🧠 Transcript-Aware Retrieval

Transcripts are divided into overlapping windows of dialogue turns rather than being stored only as entire calls or isolated single turns.

The default configuration is:

```text
Window size = 4 turns
Stride      = 2 turns
```

Each chunk retains its original transcript ID and turn indices so that retrieved evidence can be traced back to the source conversation.

### 🔎 Semantic Retrieval

Sentence Transformers are used to convert conversation chunks into dense vectors.

FAISS then performs efficient vector similarity search to retrieve dialogue that is semantically relevant to a user's question, even when the exact query words do not appear in the transcript.

### 🔄 Conversational Follow-up

The system maintains conversation history so that follow-up queries can be interpreted in the context of previous questions and answers.

For example:

```text
User:
Why are billing calls escalating?

System:
...

User:
Which agent behaviours contribute to this?

System:
...
```

The follow-up question can be rewritten or interpreted using the previous conversation context before retrieval.

### 🛡️ Grounded Answer Generation

The query engine provides retrieved evidence to the LLM and uses structured output to separate:

* business event
* contributing factors
* supporting evidence
* causal/conversational chain
* final explanation

The system is designed to avoid making unsupported claims when sufficient relevant evidence is unavailable.

---

# 📂 Directory Structure & File Guide

## 1. Data Preparation & Label Verification

### `explore_json_structure.py`

Inspects the raw transcript JSON and prints:

* total number of transcripts
* top-level keys
* metadata fields
* basic structure of nested arrays/objects

This was used to understand the structure of the 19,621-transcript dataset before building downstream processing.

### `keyword_rules.py`

Defines heuristic keyword rules for the three business events:

```text
escalation
refund
churn
```

Rules can also specify which speaker should trigger the rule, such as `Customer` or `any`.

### `keyword_labeling.py`

Applies the keyword rules to every transcript.

For matching turns, it records:

* transcript ID
* turn index
* speaker
* matched keyword
* original dialogue text

The resulting labels are written to:

```text
data/labels.jsonl
```

Keyword labels serve as an initial heuristic signal rather than definitive ground truth.

### `llm_verify_labels.py`

Uses an LLM to inspect candidate conversations and verify whether the corresponding business event actually occurred.

The verified results are written to:

```text
data/llm_verified_labels.jsonl
```

This stage is intended to reduce false positives introduced by simple keyword matching.

### `compare_keyword_vs_llm.py`

Compares keyword-based decisions with LLM-verified decisions to measure the disagreement between the two labeling approaches.

This provides a basis for evaluating how noisy the initial heuristic labels are.

---

# 2. Macro Pipeline — Statistical Pattern Extraction

### `feature_extractor.py`

Converts each conversation into a structured set of numerical features.

Examples include:

```text
num_turns
customer_turn_ratio
repeated_customer_turns
customer_question_count
agent_apology_count
sentiment_first
sentiment_last
sentiment_delta
sentiment_volatility
sentiment_slope
negative_customer_turn_count
```

Sentiment features are computed using **VADER**.

The output is:

```text
data/features.jsonl
```

The event labels used by this stage can come from the LLM-verified labels, with keyword labels used as a fallback when verified labels are unavailable.

### `pattern_mining.py`

Uses the structured conversation features to discover corpus-level relationships for:

```text
escalation
refund
churn
```

Two models are used:

#### Logistic Regression

Provides:

* standardized coefficients
* coefficient direction
* odds ratios
* 5-fold cross-validated ROC-AUC

#### Random Forest + SHAP

Provides:

* non-linear feature relationships
* SHAP-based feature importance
* 5-fold cross-validated ROC-AUC

The results are used as **statistical evidence of associations and predictive patterns**, not as mathematical proof of causation.

The analysis can also be restricted to a specific intent using `--intent-filter`.

For example:

```text
"What patterns are associated with escalations in billing-related conversations?"
```

can be investigated within a specific intent subset.

---

# 3. Micro Pipeline — Semantic Retrieval

### `chunk_transcripts.py`

Splits each transcript into overlapping windows of consecutive dialogue turns.

Default:

```text
window size = 4
stride      = 2
```

For example:

```text
Chunk 1 → turns 0–3
Chunk 2 → turns 2–5
Chunk 3 → turns 4–7
Chunk 4 → turns 6–9
```

The overlap preserves local conversational context while keeping retrieved evidence specific enough to trace to individual dialogue spans.

Each chunk stores:

* `chunk_id`
* `transcript_id`
* `start_turn_index`
* `end_turn_index`
* dialogue text
* intent
* reason for call
* event labels

Output:

```text
data/chunks.jsonl
```

### `build_vector_index.py`

Uses the pretrained:

```text
sentence-transformers/all-MiniLM-L6-v2
```

model to convert each dialogue chunk into a dense embedding vector.

The embeddings are then stored in a FAISS index for efficient semantic similarity search.

Typical outputs include:

```text
data/faiss.index
data/chunk_metadata.json
```

where the exact metadata filename depends on the implementation of `build_vector_index.py`.

---

# 4. Query Engine & Application

### `rag_query.py`

The stateless retrieval and generation layer.

Conceptually:

```text
User query
    ↓
Query embedding
    ↓
FAISS search
    ↓
Relevant dialogue chunks
    ↓
Evidence filtering / deduplication
    ↓
LLM
    ↓
Structured explanation
```

The query engine is responsible for combining retrieved conversational evidence with the statistical evidence produced by the macro pipeline.

The LLM is prompted to generate structured output containing the relevant business event, contributing factors, evidence, and explanation.

### `conversational_query.py`

The stateful query layer used for Task 2.

It stores conversation history and uses previous interactions to interpret context-dependent follow-up questions.

For example:

```text
Question 1:
Why are billing calls escalating?

Question 2:
Which agent behaviours are responsible?
```

The second question can be interpreted in the context of the first before retrieval is performed.

### `app.py`

Streamlit application providing the interactive interface for:

* submitting analytical questions
* viewing generated explanations
* viewing retrieved evidence
* inspecting statistical insights
* interacting with follow-up questions

---

# 🚀 Step-by-Step Setup

## Step 1: Environment Setup

Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/YourUsername/causal-rationale-engine.git
cd causal-rationale-engine

python -m venv venv

# Windows PowerShell
.\venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

---

## Step 2: Set the API Key

The system uses the Groq API for LLM inference.

### Windows PowerShell

```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
```

### Mac/Linux

```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

---

# Step 3: Run the Data Pipeline

The following stages should be executed in dependency order.

## 3.1 Generate Initial Keyword Labels

```powershell
python keyword_labeling.py `
    --input data/final_transcripts.json `
    --output data/labels.jsonl
```

This produces:

```text
data/labels.jsonl
```

---

## 3.2 Run LLM Label Verification

Run the LLM verification script according to the arguments defined in:

```text
llm_verify_labels.py
```

The resulting verified labels should be saved as:

```text
data/llm_verified_labels.jsonl
```

---

## 3.3 Extract Structured Conversation Features

After verified labels are available:

```powershell
python feature_extractor.py `
    --transcripts data/final_transcripts.json `
    --labels data/labels.jsonl `
    --verified data/llm_verified_labels.jsonl `
    --output data/features.jsonl
```

This produces:

```text
data/features.jsonl
```

---

## 3.4 Mine Global Statistical Patterns

For a single event:

```powershell
python pattern_mining.py `
    --features data/features.jsonl `
    --event escalation
```

For all three events:

```powershell
python pattern_mining.py `
    --features data/features.jsonl `
    --event all
```

For topic-specific analysis:

```powershell
python pattern_mining.py `
    --features data/features.jsonl `
    --event escalation `
    --intent-filter "Delay Management"
```

---

## 3.5 Create Dialogue Chunks

```powershell
python chunk_transcripts.py `
    --transcripts data/final_transcripts.json `
    --labels data/labels.jsonl `
    --verified data/llm_verified_labels.jsonl `
    --output data/chunks.jsonl `
    --window-size 4 `
    --stride 2
```

This produces the chunked conversational corpus used by the retrieval layer.

---

## 3.6 Build the FAISS Vector Index

Run:

```powershell
python build_vector_index.py
```

using the input/output paths expected by the script.

The resulting FAISS index and associated metadata are then used by `rag_query.py`.

---

# Step 4: Launch the Interactive Dashboard

Once the required data files, statistical analysis outputs, vector index, and API key are available:

```powershell
streamlit run app.py
```

The Streamlit application will normally become available at:

```text
http://localhost:8501
```

---

# 🧠 Overall Architecture

```text
                    19,621 TRANSCRIPTS
                            │
                            ▼
                  ┌──────────────────┐
                  │ Data Preparation │
                  └────────┬─────────┘
                           │
                LLM-Verified Labels
                           │
                ┌──────────┴──────────┐
                │                     │
                ▼                     ▼
        MACRO EVIDENCE           MICRO EVIDENCE
                │                     │
                ▼                     ▼
      Feature Extraction         Transcript Chunking
                │                     │
                ▼                     ▼
       Logistic Regression      Sentence Transformers
                │                     │
        Random Forest + SHAP          ▼
                │                    FAISS
                │                     │
                ▼                     ▼
      Global Statistical         Relevant Dialogue
          Patterns                   Evidence
                │                     │
                └──────────┬──────────┘
                           ▼
                      Query Engine
                           │
                           ▼
                          LLM
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
           Factors      Evidence    Causal Chain
              │            │            │
              └────────────┴────────────┘
                           ▼
                  Final Explanation
                           │
                           ▼
                 Conversational Memory
                           │
                           ▼
                     Follow-up Query
```

---

# 🎯 What Makes the Architecture Different

A basic RAG system mainly answers:

> "What relevant text can I find?"

This system attempts to answer a broader question:

> **"What patterns are associated with this business outcome across the corpus, and which specific dialogue spans provide evidence for those patterns?"**

The **macro layer** provides corpus-level statistical context.

The **micro layer** provides concrete conversational evidence.

Together, they provide a more interpretable basis for evidence-grounded explanations.

---

# ⚠️ Important Limitations

The statistical models identify **associations and predictive patterns**; Logistic Regression, Random Forest, and SHAP alone do not prove that a conversational feature caused a business outcome.

Similarly, an LLM-generated explanation should not be treated as causal proof merely because it cites dialogue.

Therefore, explanations should distinguish between:

```text
Observed evidence
        +
Statistical association
        +
Likely conversational mechanism
```

rather than claiming definitive causation without appropriate causal-identification methodology.

The dataset is copyrighted and must only be used for the internal hackathon.
