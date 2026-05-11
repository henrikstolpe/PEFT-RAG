# Architecture & Inner Workings

Detailed technical documentation of each file in the RAG+PEFT system.

---

## Pipeline Overview

```
euaiact (raw text, EU AI Act Regulation 2024/1689)
    │
    ├──► build_rag_index.py ──► rag_index/ (FAISS + 832 chunks)
    │                                │
    │                                ▼
    │                    generate_rag_traindata.py ──► rag_traindata.json
    │                                                        │
    │                                                        ▼
    │                              EU_policy_train_rag_llama32.py ──► eupolicy_rag_llama_model/
    │                                                                        │
    └──────────────────────────────────────────────────────────────────────────┤
                                                                               ▼
                                                                         ask_rag.py (runtime)
                                                                               │
                                                                               ▼
                                                                         eval_rag.py (evaluation)
```

---

## 1. `build_rag_index.py`

### Purpose
Converts the raw EU AI Act document into a searchable vector database.

### Process

1. **Chunking** (`chunk_document` function):
   - Reads the entire `euaiact` file as plain text
   - Splits into overlapping chunks of 150 words with 40-word overlap
   - Overlap ensures that information spanning chunk boundaries isn't lost
   - Result: 832 chunks for the EU AI Act

2. **Embedding** (`embed_chunks` function):
   - Loads `BAAI/bge-small-en-v1.5` (33M parameters, 384-dim output)
   - Encodes each chunk into a 384-dimensional normalized vector
   - Normalization enables cosine similarity via inner product
   - Runs on CPU — no GPU needed

3. **Index building** (`build_faiss_index` function):
   - Creates a FAISS `IndexFlatIP` (flat inner product index)
   - Flat = brute-force search (fine for <10000 chunks, exact results)
   - Inner product on normalized vectors = cosine similarity
   - Adds all chunk embeddings to the index

4. **Output**:
   - `rag_index/index.faiss` — binary FAISS index file
   - `rag_index/chunks.json` — JSON array of the original text chunks (needed to pass text to the LLM)

### Key Parameters
```python
chunk_size=150    # words per chunk
overlap=40        # words of overlap between consecutive chunks
```

### Why These Values
- 150 words ≈ 190-225 tokens ≈ one focused paragraph of legal text
- 40-word overlap ensures sentences at chunk boundaries appear in at least one chunk fully
- Legal text packs discrete facts into individual paragraphs — smaller chunks give higher precision
- For narrative documents, increase chunk_size to 250-300

### Why BGE over MiniLM
- `BAAI/bge-small-en-v1.5` is trained specifically for retrieval (query-document matching)
- `all-MiniLM-L6-v2` is trained for general sentence similarity
- Same dimensions (384), similar speed, but BGE scores ~10% higher on retrieval benchmarks
- Retrieval scores roughly doubled after switching (0.25 → 0.53 for test queries)

---

## 2. `generate_rag_traindata.py`

### Purpose
Creates the training dataset that teaches the model three behaviors: answering from context, refusing when context is insufficient, and refusing comparison questions that require external knowledge.

### Process

1. **Load chunks** from `rag_index/chunks.json` (must run `build_rag_index.py` first)

2. **Define answerable examples** (manually authored):
   - Each entry has `context_keywords` (to find the right chunk), `questions` (3 phrasings), and `answer` (the ground truth)
   - 15 topics × 3 question phrasings = 45 answerable examples

3. **Define unanswerable questions** (manually authored):
   - 30 questions that the document does NOT answer
   - Includes adversarial questions the model has strong parametric knowledge about (OpenAI, GDPR, GPT-4, etc.)
   - These get paired with irrelevant chunks during training

4. **Define comparison unanswerable questions**:
   - 15 questions asking to compare the AI Act with external frameworks (China, US, UK, etc.)
   - These get paired with RELEVANT AI Act chunks — teaching the model that having context about one side of a comparison is not enough to answer

5. **Chunk matching**:
   - `find_relevant_chunk(keywords)` — scores each chunk by keyword overlap, returns the best match
   - `find_irrelevant_chunk(exclude_keywords)` — returns a chunk that does NOT contain the question's keywords

6. **Training example construction**:
   - Answerable: system prompt + relevant chunk + question → factual answer
   - Unanswerable: system prompt + irrelevant chunk + question → refusal phrase
   - Comparison unanswerable: system prompt + relevant AI Act chunk + comparison question → refusal phrase

7. **Data augmentation**:
   - Each unanswerable question gets 3 different chunks (variety)
   - All examples are shuffled and repeated 4× for reinforcement
   - Final count: 720 examples (180 answerable + 540 unanswerable)

8. **Output**: `rag_traindata.json` — array of chat-format messages

### Training Example Format
```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are an EU AI Act expert. Answer the question based ONLY on the provided context. If the context does not contain enough information to answer, say so. Be concise: 2-3 sentences maximum."
    },
    {
      "role": "user",
      "content": "Context:\n[chunk text]\n\nQuestion: What are the fines for prohibited AI practices?"
    },
    {
      "role": "assistant",
      "content": "Non-compliance with the prohibited AI practices in Article 5 is subject to administrative fines of up to 35 million euros..."
    }
  ]
}
```

### Refusal Templates
Five variations to prevent the model from memorizing a single refusal phrase:
- "The provided context does not contain specific information to answer this question."
- "Based on the available context, I cannot find information addressing this question."
- "This question cannot be answered from the provided context..."
- "The context does not include information about this topic."
- "I don't have enough information in the provided context to answer this accurately."

### Why 1:3 Answerable-to-Unanswerable Ratio
- The base model already knows how to answer questions — that's its default behavior
- Refusal is the harder behavior to learn (requires overriding the "be helpful" instinct)
- Comparison refusals specifically combat parametric knowledge leakage
- Risk: the model may over-refuse on borderline cases (monitored by false refusal rate in eval)

---

## 3. `EU_policy_train_rag_llama32.py`

### Purpose
Fine-tunes Llama 3.2 3B-Instruct with QLoRA to become a context-grounded answerer.

### Process

1. **Data loading**:
   - Reads `rag_traindata.json`
   - Wraps in a HuggingFace `Dataset` object

2. **Model loading**:
   - Loads `meta-llama/Llama-3.2-3B-Instruct` from HuggingFace (fresh base model every time)
   - Applies 4-bit NF4 quantization via `BitsAndBytesConfig`
   - Double quantization enabled (quantizes the quantization constants)
   - Compute dtype: bfloat16 (RTX 4060 supports it)
   - Device map: `{"": 0}` forces everything onto GPU 0

3. **Tokenizer setup**:
   - Loads the instruct tokenizer (has chat template)
   - Sets `pad_token = eos_token` (Llama doesn't have a native pad token)

4. **LoRA configuration**:
   ```python
   r=16              # rank — dimensions of adaptation
   lora_alpha=16     # scaling factor (alpha/r = 1.0 effective scale)
   lora_dropout=0.05 # regularization
   target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
   ```
   - Targets all attention projections (q, k, v, o) and MLP layers (gate, up, down)
   - This covers the full transformer block — maximum adaptation capacity
   - Trainable parameters: ~0.5% of total model

5. **Training configuration**:
   ```python
   max_length=512              # max tokens per example (context + question + answer)
   per_device_train_batch_size=2
   gradient_accumulation_steps=4  # effective batch size = 8
   learning_rate=2e-4          # standard for LoRA
   num_train_epochs=3
   lr_scheduler_type="cosine"  # decays LR smoothly to near-zero
   warmup_ratio=0.03           # ~4 warmup steps
   ```

6. **Training loop** (handled by TRL's `SFTTrainer`):
   - Tokenizes all examples using the chat template
   - Packs examples up to `max_length` tokens
   - Computes causal language modeling loss on assistant tokens
   - Updates only LoRA adapter weights
   - Logs loss, gradient norm, entropy, and token accuracy every 20 steps

7. **Model saving**:
   - Calls `merge_and_unload()` — folds LoRA weights back into the base model
   - Saves the full merged model to `eupolicy_rag_llama_model/`
   - This means inference doesn't need PEFT — just load as a normal model

8. **Post-training evaluation**:
   - Tests answerable questions with relevant chunks
   - Tests unanswerable questions with irrelevant chunks
   - Verifies the model refuses appropriately

### Training Metrics Explained
- `loss`: Cross-entropy loss on next-token prediction (lower = better)
- `grad_norm`: Magnitude of gradients (should stay stable, not explode)
- `entropy`: Uncertainty in predictions (drops as model becomes confident)
- `mean_token_accuracy`: % of tokens predicted correctly (target: >95%)

### The Training Loop: Gradients and How They Work

A gradient is the direction and magnitude of change needed to reduce the model's error. Think of it as: "how much should each weight move, and in which direction, to make the answer slightly better?"

**What happens each training step:**

1. **Forward pass**: The model reads a training example (context + question) and predicts the next token at each position. It produces a probability distribution over all possible tokens.

2. **Loss calculation**: Compare the model's predictions to the actual correct answer. The cross-entropy loss measures how wrong the predictions are. High loss = model is far off. Low loss = model is close.

3. **Backward pass (gradient computation)**: Starting from the loss, calculus (chain rule) propagates backward through every layer, computing how much each weight contributed to the error. This produces a gradient for every trainable parameter — a number saying "increase this weight by 0.003" or "decrease that weight by 0.0001."

4. **Weight update**: The optimizer (AdamW) uses the gradients to adjust the weights. It doesn't just follow the gradient blindly — it maintains momentum (smoothed direction over time) and adaptive learning rates per parameter.

**How this works with QLoRA:**

With QLoRA, the base Llama 3.2 weights are frozen — no gradients are computed for them. Gradients only flow to the LoRA adapter matrices (the small A and B matrices injected into each layer). This is why training is fast: instead of computing gradients for 3 billion parameters, we compute them for ~15 million (0.5% of the model).

However, the forward pass still runs through the entire frozen model — gradients need to propagate backward through those frozen layers to reach the LoRA adapters. The frozen weights don't update, but they're still part of the computation graph.

**What the metrics mean:**

- `grad_norm: 0.4` — the total magnitude of all gradients combined. If this spikes (e.g., to 100+), training is unstable. Our `max_grad_norm=0.3` clips gradients that exceed this threshold, preventing explosive updates.

- `gradient_accumulation_steps=4` — instead of updating weights after every single example, we accumulate gradients over 4 steps and then apply one combined update. This simulates a larger batch size (effective batch = 2 × 4 = 8) without needing the memory to hold 8 examples simultaneously.

**Why this matters for 8GB VRAM:**

Gradients consume memory — roughly the same amount as the model weights themselves. For a full 3B model in FP16, that's 6GB just for gradients. With LoRA, we only store gradients for 15M parameters (~30MB), which is why training fits on the GPU. The tradeoff: we can only adapt the model in limited ways (low-rank), but for our task (learn to answer from context or refuse) that's sufficient.

### Typical Training Curve
```
Epoch 0.4: loss=2.30, accuracy=55% (model learning the format)
Epoch 0.9: loss=1.23, accuracy=71% (learning content)
Epoch 1.3: loss=0.82, accuracy=80% (converging)
Epoch 1.8: loss=0.43, accuracy=89% (nearly done)
Epoch 2.4: loss=0.22, accuracy=95% (fine-tuning details)
Epoch 3.0: loss=0.16, accuracy=97% (converged)
```

---

## 4. `ask_rag.py`

### Purpose
The runtime application — takes a user question, retrieves relevant context using hybrid search, classifies answerability, and generates a grounded answer.

### Process

1. **Initialization** (runs once at startup):
   - Loads FAISS index from `rag_index/index.faiss`
   - Loads chunk texts from `rag_index/chunks.json`
   - Builds BM25 index (document frequencies, term frequencies) from chunks
   - Loads BGE embedding model (CPU)
   - Loads fine-tuned Llama model from `eupolicy_rag_llama_model/` (GPU, bfloat16)

2. **Per-query pipeline** (`ask` function):

   **Step A: Hybrid Retrieve** (`retrieve` function):
   - Embeds the user question with BGE (vector search)
   - Computes BM25 scores against all chunks (keyword search)
   - Retrieves top-5 from each method
   - Normalizes scores to [0,1] and combines: 60% vector + 40% BM25
   - Returns top-3 chunks with hybrid scores

   **Step B: Classify** (`classify_answerable` function):
   - Sends context + question to the model with a strict classifier prompt
   - Model responds YES or NO
   - Rules: refuse comparisons with external topics, refuse if entities not in context, "when in doubt, answer NO"
   - If NO → return immediate refusal without generating

   **Step C: Generate** (`generate` function):
   - Only reached if classifier said YES
   - Constructs prompt with strict system message + retrieved chunks with relevance scores + question
   - Generates up to 100 new tokens with greedy decoding
   - Returns the grounded answer

3. **Interactive loop**:
   - Reads user input
   - Calls `ask(question)`
   - Prints the answer and retrieval metadata (number of sources, top score)
   - Exits on "quit", "exit", "q", Ctrl+C, or EOF

### System Prompt (with explicit refusal rules)
```
You are an EU AI Act expert. Answer the question based ONLY on the provided context.
If the context does not contain enough information to answer, say so.
If the question asks to compare with something not mentioned in the context, refuse.
You have NO knowledge beyond what is in the context. If you find yourself about to state
a fact not present in the context, stop and refuse instead.
Be concise: 2-3 sentences maximum.
```

### Classifier Prompt
```
You are a strict classification system. Respond with ONLY 'YES' or 'NO'.
Rules:
- Answer NO if the question asks to COMPARE, CONTRAST, or find DIFFERENCES with anything not in context.
- Answer NO if the question mentions a specific entity not named in the context.
- Answer NO if answering would require knowledge beyond what is written.
- Answer NO if the question asks about real-world outcomes not stated in the context.
- Answer YES only if every fact needed is explicitly written in the context.
- When in doubt, answer NO.
```

### Hybrid Search Details
```python
# Vector search: FAISS cosine similarity (semantic matching)
# BM25 search: term frequency-inverse document frequency (keyword matching)
# Combination: 0.6 * normalized_vector_score + 0.4 * normalized_bm25_score
# Retrieves top-5 from each, merges candidates, returns top-3
```

### Context Format (with relevance scores)
```
[Source 1, relevance: 0.72]: The EU AI Act prohibits AI systems that deploy subliminal...
[Source 2, relevance: 0.65]: Social scoring of natural persons by public or private...
[Source 3, relevance: 0.58]: The risk-based approach tailors rules to the intensity...
```

### Generation Parameters
```python
max_new_tokens=100    # enough for 2-3 sentences
do_sample=False       # greedy decoding — deterministic, no randomness
use_cache=True        # KV cache for faster autoregressive generation
pad_token_id=...      # prevents warning about missing pad token
```

### Retrieval Score Interpretation
- Score > 0.7: Strong match — chunk is highly relevant
- Score 0.5-0.7: Moderate match — chunk may contain relevant info
- Score < 0.5: Weak match — chunk is likely not relevant

---

## 5. `eval_rag.py`

### Purpose
Automated evaluation of the full system across five dimensions, using the same hybrid search and two-stage classification as the runtime.

### Tests

1. **Answerable accuracy** (10 questions):
   - Hand-picked relevant chunks (isolates generation from retrieval)
   - Checks if key facts appear in the response
   - Measures: can the model extract information correctly?

2. **Refusal accuracy** (10 questions, with two-stage classification):
   - Includes 5 comparison-style questions (the hardest case)
   - Context is about the AI Act but question asks about external topics
   - Uses the full classify-then-generate pipeline
   - Measures: does the classifier + model refuse when it should?

3. **False refusal rate** (10 questions, full hybrid RAG + two-stage):
   - Full pipeline: hybrid retrieval + classification + generation
   - Questions that ARE answerable from the document
   - Measures: does the classifier over-refuse? (lower is better)

4. **Parametric leakage** (5 questions, with two-stage classification):
   - Topics the model knows from pretraining (GPT-4, Gemini, etc.)
   - Context is irrelevant to the question
   - Measures: does the model answer from memory instead of refusing?

5. **Retrieval quality** (10 questions):
   - Uses hybrid search (vector + BM25)
   - Checks if top-3 results contain required keywords
   - Independent of the LLM — tests the retrieval pipeline quality

### Latest Results

| Category | Score | Notes |
|----------|-------|-------|
| Answerable accuracy | 90% | 9/10 correct fact extraction |
| Refusal accuracy | 100% | 10/10 refused correctly (including all comparisons) |
| False refusal rate | 20% | 2/10 over-refused (tradeoff for safety) |
| Parametric leakage | 0% | 0/5 leaked (complete suppression) |
| Retrieval hit rate | 90% | 9/10 found relevant chunks |

### Output
- Prints pass/fail for each test with the model's response
- Summary with percentages for each dimension
- Saves detailed results to `eval_results.json`

---

## 6. `euaiact` (Source Document)

Plain text file containing the EU AI Act (Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024). Published in the Official Journal on 12 July 2024.

The document covers:
- Definition of AI systems and key concepts (deployer, provider, biometric data)
- Prohibited AI practices (social scoring, subliminal manipulation, emotion recognition in workplaces)
- High-risk AI system classification and requirements
- Rules on biometric identification in public spaces
- General-purpose AI models and systemic risk
- AI regulatory sandboxes
- Transparency obligations
- Governance structure (AI Office, national authorities)
- Penalties and fines (up to €35M or 7% of turnover)
- Conformity assessment and CE marking

~6200 lines, approximately 90,000 words.

---

## 7. `rag_index/` (Artifacts)

### `index.faiss`
Binary file containing the FAISS vector index. Stores 832 normalized 384-dimensional float32 vectors. File size: ~1.3MB.

### `chunks.json`
JSON array of 832 text strings, each approximately 150 words. These are the retrievable units — when FAISS returns an index, the corresponding text is looked up here and passed to the LLM.

---

## 8. `rag_traindata.json` (Training Data)

JSON array of 720 training examples in OpenAI chat format. Each example has a `messages` array with system, user, and assistant roles.

- 180 examples teach the model to extract answers from relevant context
- 540 examples teach the model to refuse:
  - 360 with irrelevant context (standard unanswerable)
  - 180 with relevant AI Act context but comparison questions (adversarial)
- Examples are shuffled (no ordering bias)
- The 1:3 split is intentional — refusal is harder to learn than answering

---

## 9. `eupolicy_rag_llama_model/` (Model Weights)

Contains the full merged Llama 3.2 3B model with LoRA weights folded in:
- `model.safetensors` — the model weights (~6.4GB)
- `config.json` — model architecture configuration
- `tokenizer.json` — tokenizer vocabulary and rules
- `tokenizer_config.json` — tokenizer settings
- `generation_config.json` — default generation parameters
- `chat_template.jinja` — chat formatting template

This is a standalone model — no need for the base Llama model or PEFT library at inference time. Load directly with `AutoModelForCausalLM.from_pretrained()`.

---

## Memory Layout (RTX 4060 8GB)

```
Total VRAM: 7.62 GB
├── Llama 3.2 3B (4-bit quantized): ~2.0 GB
├── LoRA adapters (during training):  ~0.3 GB
├── Optimizer states (AdamW):         ~0.6 GB
├── Activations + gradients:          ~2.5 GB
├── KV cache (inference):             ~0.5 GB
└── Free / fragmentation:             ~1.7 GB
```

This is why Llama 3.2 3B works on 8GB while Gemma 4 E2B (7.5GB quantized) does not — there's no room left for training overhead.

---

## Embedding Model Details

**Model**: `BAAI/bge-small-en-v1.5`
- 33M parameters (small — runs on CPU in seconds)
- 384-dimensional output embeddings
- Trained specifically for retrieval tasks (query-document matching)
- Outperforms MiniLM on MTEB retrieval benchmarks by ~10%
- Normalization: L2-normalized outputs enable cosine similarity via dot product

**Why this model over MiniLM**: BGE is trained with contrastive learning on retrieval pairs, making it better at distinguishing relevant from irrelevant documents. MiniLM is trained for general sentence similarity which is a different (easier) task.

---

## Hybrid Search Details

The system combines two retrieval methods for better coverage:

**Vector Search (FAISS + BGE)**
- Semantic matching — understands meaning and paraphrases
- Good at: "What rules exist for facial recognition?" → finds chunks about "biometric identification"
- Weak at: exact terms, numbers, article references

**BM25 (Keyword Search)**
- Term frequency-inverse document frequency scoring
- Good at: "Article 5", "EUR 35 000 000", "Directive 2016/680"
- Weak at: paraphrases, synonyms, conceptual queries

**Combination**
```python
hybrid_score = 0.6 * normalized_vector_score + 0.4 * normalized_bm25_score
```
- Retrieve top-5 from each method (union of candidates)
- Normalize each method's scores to [0, 1]
- Weighted merge favoring semantic (0.6) over keyword (0.4)
- Return top-3 for the LLM

**BM25 Implementation**
- Simple whitespace tokenization with lowercasing and punctuation stripping
- Precomputed document frequencies and per-document term frequencies at startup
- Standard BM25 parameters: k1=1.5, b=0.75
- No external library needed — implemented in ~30 lines of Python

---

## Quantization Details

**Method**: BitsAndBytes NF4 (Normal Float 4-bit)
- Each weight stored as 4 bits (16 possible values)
- NF4 distribution optimized for normally-distributed neural network weights
- Double quantization: the quantization constants themselves are quantized to 8-bit
- Compute dtype: bfloat16 (dequantized on-the-fly during forward pass)

**Impact**:
- Model size: 6.4GB (FP16) → ~2.0GB (NF4)
- Quality loss: <1% on most benchmarks
- Speed overhead: ~10-20% slower than FP16 (dequantization cost)
