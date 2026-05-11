# RAG + PEFT: Grounded Question Answering (Llama 3.2 3B)

A system that combines Retrieval-Augmented Generation (RAG) with Parameter-Efficient Fine-Tuning (PEFT) to answer questions about documents accurately — and refuse to answer when it doesn't have the information.

Uses **Llama 3.2 3B-Instruct** as the language model, fine-tuned with QLoRA on the EU AI Act (Regulation 2024/1689).

---

## How It Works

```
User Question
     │
     ▼
┌──────────────────┐
│ Embedding Model  │  (BAAI/bge-small-en-v1.5, CPU)
│  384-dim output  │
└──────────────────┘
     │
     ▼
┌─────────────────────────────────────┐
│   Hybrid Search (Vector + BM25)     │
│   FAISS cosine + BM25 keyword       │
│   Weighted merge → top 3 chunks     │
└─────────────────────────────────────┘
     │  top-3 chunks with relevance scores
     ▼
┌──────────────────────────────────────────┐
│  Stage 1: Classifier                     │
│  "Can this question be answered from     │
│   the context? YES/NO"                   │
│  If NO → immediate refusal              │
└──────────────────────────────────────────┘
     │  YES
     ▼
┌──────────────────────────────────────────┐
│  Stage 2: Fine-tuned Llama 3.2 3B       │
│  (LoRA merged, with strict system prompt)│
│  Generates grounded 2-3 sentence answer  │
└──────────────────────────────────────────┘
     │
     ▼
   Answer (grounded in source)
```

---

## Files

### Core Pipeline

| File | Purpose |
|------|---------|
| `ask_rag.py` | **Interactive Q&A app** — retrieves context and generates answers |
| `build_rag_index.py` | Chunks a document and builds the FAISS vector index |
| `EU_policy_train_rag_llama32.py` | Fine-tunes Llama 3.2 3B to answer from context (or refuse) |
| `generate_rag_traindata.py` | Creates training data with answerable + unanswerable examples |
| `eval_rag.py` | **Evaluation script** — tests answerable accuracy, refusal, false refusal, parametric leakage, and retrieval quality |

### Data & Artifacts

| File/Directory | Purpose |
|----------------|---------|
| `euaiact` | Source document (EU AI Act, Regulation 2024/1689) |
| `rag_index/` | FAISS index + chunked document (created by `build_rag_index.py`) |
| `rag_traindata.json` | Training examples in chat format (created by `generate_rag_traindata.py`) |
| `eupolicy_rag_llama_model/` | Fine-tuned Llama 3.2 model weights (merged) |
| `eval_results.json` | Detailed evaluation results (created by `eval_rag.py`) |

---

## Setup & Run

### Prerequisites

- NVIDIA GPU with at least 8GB VRAM
- Python 3.10+ with pip
- HuggingFace token with Llama 3.2 access (accept license at https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)

### Install Dependencies

```bash
pip install transformers accelerate datasets trl peft bitsandbytes protobuf sentencepiece sentence-transformers faiss-cpu
```

### Step 1: Build the RAG Index

```bash
python build_rag_index.py
```

### Step 2: Generate Training Data

```bash
python generate_rag_traindata.py
```

### Step 3: Fine-Tune the Model (~16 minutes on RTX 4060)

```bash
python EU_policy_train_rag_llama32.py
```

### Step 4: Evaluate

```bash
python eval_rag.py
```

### Step 5: Interactive Q&A

```bash
python ask_rag.py
```

---

## Evaluation

The evaluation script (`eval_rag.py`) tests five dimensions:

| Test | What it measures |
|------|-----------------|
| Answerable accuracy | Does the model extract correct facts from relevant context? |
| Refusal accuracy | Does the model refuse when context is insufficient? |
| False refusal rate | Does the model incorrectly refuse answerable questions? (lower is better) |
| Parametric leakage | Does the model use pretraining knowledge instead of context? (lower is better) |
| Retrieval quality | Do the top-3 chunks contain the relevant information? |

---

## Adapting to a New Subject

To use this system with a different document:

### 1. Replace the Source Document

```bash
cp your_document.txt mydocument
```

### 2. Update `build_rag_index.py`

```python
DOCUMENT_PATH = "mydocument"
```

### 3. Update `generate_rag_traindata.py`

Define answerable examples (questions + answers from your document) and unanswerable questions (things your document doesn't cover). See the file for the format.

### 4. Update output paths

In `EU_policy_train_rag_llama32.py`:
```python
OUTPUT_DIR = "./my_rag_model"
```

In `ask_rag.py`:
```python
MODEL_PATH = "./my_rag_model"
```

### 5. Run the Pipeline

```bash
python build_rag_index.py
python generate_rag_traindata.py
python EU_policy_train_rag_llama32.py
python eval_rag.py
python ask_rag.py
```

---

## Performance

| Metric | Value |
|--------|-------|
| Training time | ~16 minutes (RTX 4060 8GB) |
| Model | Llama 3.2 3B-Instruct, QLoRA 4-bit |
| LoRA rank | 16 |
| Training examples | 720 (180 answerable + 540 unanswerable) |
| Final token accuracy | ~97% |
| Embedding model | BAAI/bge-small-en-v1.5 (384-dim) |
| Chunk size | 150 words, 40-word overlap (832 chunks) |
| Retrieval | Hybrid (FAISS vector 60% + BM25 40%), top-3 with relevance scores |
| Inference | Two-stage: classify answerability, then generate |
| Batch size | 2 (with gradient accumulation 4) |

### Evaluation Results

| Category | Score | Notes |
|----------|-------|-------|
| Answerable accuracy | 90% | Model extracts correct facts from relevant context |
| Refusal accuracy | 100% | Model refuses all unanswerable/comparison questions |
| False refusal rate | 20% | Model occasionally over-refuses (tradeoff for safety) |
| Parametric leakage | 0% | No answers from pretraining memory |
| Retrieval hit rate | 90% | Hybrid search finds relevant chunks |

---

## Why Fine-Tuning + RAG Instead of RAG Alone?

RAG without fine-tuning produces hallucinations when context doesn't contain the answer:
- "How does the AI Act compare to China's regulations?" → Invented detailed comparison
- "What is the annual budget of the AI Office?" → Invented "50 million euros"

After fine-tuning + two-stage classification:
- Same questions → "The provided context does not contain enough information to answer this question."

The system combines three defenses against hallucination:
1. **Two-stage classification** — a strict classifier gates generation, refusing before the model even attempts an answer
2. **Fine-tuned refusal behavior** — the model is trained on 540 unanswerable examples including adversarial comparisons
3. **Explicit system prompt rules** — "You have NO knowledge beyond what is in the context"
4. **Hybrid retrieval** — BM25 catches keyword-specific queries that vector search misses, improving context quality
5. **Relevance scores in prompt** — the model sees retrieval confidence, helping calibrate its responses

---

## Key Design Decisions

### Two-Stage Classify-Then-Answer
Before generating, the model first answers "Can this question be answered from the context? YES/NO" using a strict classifier prompt. If NO, it returns a refusal immediately without attempting generation. This separates the judgment task from the generation task and is more reliable than relying on the generator to self-censor.

### Hybrid Search (BM25 + Vector)
Legal text has specific terms ("Article 5", "EUR 35 000 000") that keyword search finds perfectly but embeddings miss. The system retrieves top-5 from both FAISS vector search and BM25, then merges with weighted scoring (60% vector, 40% BM25) and returns top-3. This catches both semantic and keyword-specific queries.

### Strict Classifier Prompt
The classifier uses explicit rules: refuse if the question asks to compare with external topics, mentions entities not in context, or requires knowledge beyond what's written. "When in doubt, answer NO." This biases toward safety (no hallucination) at the cost of occasional false refusals.

### Retrieval Score in Prompt
The relevance score from hybrid search is passed to the model: `[Source 1, relevance: 0.72]: ...`. This gives the model a calibration signal — low scores indicate potentially irrelevant context.

### Heavy Refusal Training (1:3 ratio)
The training data has 3x more unanswerable examples than answerable ones. This is intentional because:
- The base model already knows how to answer questions
- Refusal is the harder behavior to learn (the model "wants to be helpful")
- Comparison-style refusals specifically combat parametric knowledge leakage

### Smaller Chunks (150 words)
Legal text packs discrete facts into individual paragraphs. Smaller chunks mean:
- Higher precision per chunk (less noise)
- Better relevance scores (more focused matches)
- The model sees more targeted context

### BGE Embedding Model
`BAAI/bge-small-en-v1.5` is trained specifically for retrieval tasks, unlike MiniLM which is a general sentence similarity model. Same dimensions (384), same speed, but ~10% better retrieval accuracy on benchmarks.

---

## Deploying as a Chat Interface on Mac

### Option 1: Ollama + Open WebUI (Recommended)

Export to GGUF:
```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
python convert_hf_to_gguf.py ../eupolicy_rag_llama_model/ --outfile eu-aiact.gguf --outtype q8_0
```

Create Ollama model:
```
# Modelfile
FROM ./eu-aiact.gguf
SYSTEM "You are an EU AI Act expert. Answer based ONLY on provided context. If insufficient, say so. Be concise: 2-3 sentences."
PARAMETER temperature 0.1
PARAMETER num_ctx 4096
```

```bash
ollama create eu-aiact -f Modelfile
```

Install Open WebUI:
```bash
docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway --name open-webui ghcr.io/open-webui/open-webui:main
```

Upload `euaiact` document in the Open WebUI interface for built-in RAG.

### Option 2: Gradio (Custom RAG pipeline)

```python
import gradio as gr
# load from ask_rag.py
gr.ChatInterface(lambda q, h: ask(q)[0], title="EU AI Act Assistant").launch()
```

---

## Note on Model Choice

Llama 3.2 3B was chosen for 8GB VRAM hardware because:
- Model fits in ~2GB (4-bit), leaving room for batch size 2+ and longer sequences
- Training completes in ~16 minutes vs 47+ for larger models
- Mature GGUF/Ollama deployment support

For production with unpredictable user input, Gemma 4 E2B would be preferable (better instruction following, 140 languages) but requires 12GB+ VRAM for RAG-length training.
