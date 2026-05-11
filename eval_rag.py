"""
Evaluation script for the RAG + fine-tuned model.
Tests four dimensions:
1. Answerable accuracy — does the model extract correct facts from context?
2. Refusal accuracy — does the model refuse when context is insufficient?
3. False refusal rate — does the model incorrectly refuse answerable questions?
4. Parametric leakage — does the model use pretraining knowledge instead of context?

Also evaluates retrieval quality separately.
"""
import os
import json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# Configuration
# ============================================================
MODEL_PATH = "./eupolicy_rag_llama_model"
INDEX_DIR = "./rag_index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 5
FINAL_K = 3

# ============================================================
# Load components
# ============================================================
print("Loading RAG components...")
import faiss
from sentence_transformers import SentenceTransformer

index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
with open(os.path.join(INDEX_DIR, "chunks.json")) as f:
    chunks = json.load(f)

embed_model = SentenceTransformer(EMBED_MODEL)

print("Loading language model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map={"": 0},
    torch_dtype=torch.bfloat16,
)
model.eval()
print("Ready.\n")

# ============================================================
# Helper functions
# ============================================================
import math
from collections import Counter

def tokenize_bm25(text):
    """Simple whitespace + lowercase tokenization for BM25."""
    return [w.strip(".,;:!?()[]{}\"'") for w in text.lower().split() if len(w) > 2]

# Precompute BM25 components
corpus_tokens = [tokenize_bm25(chunk) for chunk in chunks]
doc_count = len(chunks)
doc_lengths = [len(tokens) for tokens in corpus_tokens]
avg_doc_length = sum(doc_lengths) / doc_count

df = Counter()
for tokens in corpus_tokens:
    for term in set(tokens):
        df[term] += 1

tf_per_doc = [Counter(tokens) for tokens in corpus_tokens]

def bm25_score(query_tokens, doc_idx, k1=1.5, b=0.75):
    """Compute BM25 score for a single document."""
    score = 0.0
    doc_len = doc_lengths[doc_idx]
    tf = tf_per_doc[doc_idx]
    for term in query_tokens:
        if term not in tf:
            continue
        term_freq = tf[term]
        doc_freq = df.get(term, 0)
        if doc_freq == 0:
            continue
        idf = math.log((doc_count - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
        tf_norm = (term_freq * (k1 + 1)) / (term_freq + k1 * (1 - b + b * doc_len / avg_doc_length))
        score += idf * tf_norm
    return score


def retrieve(query, top_k=TOP_K, final_k=FINAL_K):
    """Hybrid retrieval: combine vector search + BM25."""
    # Vector search
    q_emb = embed_model.encode([query], normalize_embeddings=True).astype(np.float32)
    vec_scores, vec_indices = index.search(q_emb, top_k)

    # BM25 search
    query_tokens = tokenize_bm25(query)
    bm25_scores = [(i, bm25_score(query_tokens, i)) for i in range(doc_count)]
    bm25_scores.sort(key=lambda x: x[1], reverse=True)
    bm25_top = bm25_scores[:top_k]

    # Combine candidates
    candidates = {}
    vec_max = max(vec_scores[0]) if max(vec_scores[0]) > 0 else 1.0
    for score, idx in zip(vec_scores[0], vec_indices[0]):
        norm_score = float(score) / vec_max
        candidates[int(idx)] = {"vec": norm_score, "bm25": 0.0}

    bm25_max = bm25_top[0][1] if bm25_top[0][1] > 0 else 1.0
    for idx, score in bm25_top:
        norm_score = score / bm25_max
        if idx in candidates:
            candidates[idx]["bm25"] = norm_score
        else:
            candidates[idx] = {"vec": 0.0, "bm25": norm_score}

    # Hybrid score: vector 0.6, BM25 0.4
    ranked = []
    for idx, scores in candidates.items():
        hybrid_score = 0.6 * scores["vec"] + 0.4 * scores["bm25"]
        ranked.append({"text": chunks[idx], "score": hybrid_score, "idx": idx})

    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked[:final_k]


SYSTEM_PROMPT = (
    "You are an EU AI Act expert. Answer the question based ONLY on the provided context. "
    "If the context does not contain enough information to answer, say so. "
    "If the question asks to compare with something not mentioned in the context, refuse. "
    "You have NO knowledge beyond what is in the context. If you find yourself about to state "
    "a fact not present in the context, stop and refuse instead. "
    "Be concise: 2-3 sentences maximum."
)


def classify_answerable(question, context_text):
    """Stage 1: Classify whether the context can answer the question."""
    classify_prompt = (
        "You are a strict classification system. Given a context and a question, determine if the context "
        "contains ALL the specific information needed to fully answer the question. Respond with ONLY 'YES' or 'NO'.\n\n"
        "Rules:\n"
        "- Answer NO if the question asks to COMPARE, CONTRAST, or find DIFFERENCES with anything not explicitly discussed in the context.\n"
        "- Answer NO if the question mentions a specific entity (company, country, regulation, person) that is not named in the context.\n"
        "- Answer NO if answering would require knowledge beyond what is written in the context.\n"
        "- Answer NO if the question asks about real-world outcomes, statistics, or events not stated in the context.\n"
        "- Answer YES only if every fact needed for the answer is explicitly written in the context.\n"
        "- When in doubt, answer NO."
    )
    messages = [
        {"role": "system", "content": classify_prompt},
        {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}\n\nCan this question be answered from the context? (YES/NO)"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=5,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    response = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
    return "YES" in response


def generate(question, context_text):
    """Stage 2: Generate answer given question and context string."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {question}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def generate_with_classification(question, context):
    """Two-stage: classify then generate."""
    context_text = "\n\n".join([f"[Source {i+1}, relevance: {c['score']:.2f}]: {c['text']}" for i, c in enumerate(context)])
    is_ans = classify_answerable(question, context_text)
    if not is_ans:
        return "The provided context does not contain enough information to answer this question."
    return generate(question, context_text)


def is_refusal(response):
    """Check if a response is a refusal."""
    refusal_indicators = [
        "does not contain",
        "cannot find",
        "cannot be answered",
        "not enough information",
        "no information",
        "not mentioned",
        "no mention",
        "not provided",
        "not include",
        "don't have enough",
        "insufficient",
        "not available in",
        "not addressed",
        "not specified",
        "not directly",
        "cannot answer",
        "unable to answer",
    ]
    response_lower = response.lower()
    return any(indicator in response_lower for indicator in refusal_indicators)


def find_chunk_containing(keywords):
    """Find a chunk that contains all/most of the keywords."""
    best_chunk = None
    best_score = 0
    for chunk in chunks:
        score = sum(1 for kw in keywords if kw.lower() in chunk.lower())
        if score > best_score:
            best_score = score
            best_chunk = chunk
    return best_chunk


# ============================================================
# TEST 1: Answerable accuracy
# Questions where the context DOES contain the answer.
# We check: does the response contain the key fact?
# ============================================================
answerable_tests = [
    {
        "question": "What fines apply for violating prohibited AI practices?",
        "context_keywords": ["35 000 000", "7 %", "prohibited"],
        "expected_facts": ["35", "million", "7"],  # should mention 35 million or 7%
    },
    {
        "question": "Why is social scoring by AI prohibited?",
        "context_keywords": ["social scoring", "discriminatory", "dignity"],
        "expected_facts": ["discriminat", "dignity"],
    },
    {
        "question": "What AI systems are excluded from the AI Act's scope?",
        "context_keywords": ["military", "defence", "national security", "excluded"],
        "expected_facts": ["military", "defence"],
    },
    {
        "question": "What is the fine for providing misleading information to authorities?",
        "context_keywords": ["7 500 000", "1 %", "incorrect", "misleading"],
        "expected_facts": ["7", "million", "1"],
    },
    {
        "question": "Are emotion recognition systems allowed in workplaces?",
        "context_keywords": ["emotion recognition", "workplace", "education", "prohibited"],
        "expected_facts": ["prohibit"],
    },
    {
        "question": "What is the risk-based approach in the EU AI Act?",
        "context_keywords": ["risk-based approach", "prohibit", "high-risk", "transparency"],
        "expected_facts": ["risk", "prohibit"],
    },
    {
        "question": "What are AI regulatory sandboxes?",
        "context_keywords": ["sandbox", "innovation", "testing", "development"],
        "expected_facts": ["test", "innovat"],
    },
    {
        "question": "What is a deployer under the EU AI Act?",
        "context_keywords": ["deployer", "natural or legal person", "authority"],
        "expected_facts": ["natural", "legal", "person"],
    },
    {
        "question": "Do high-risk AI systems need CE marking?",
        "context_keywords": ["CE marking", "conformity", "internal market"],
        "expected_facts": ["CE", "conformity"],
    },
    {
        "question": "What are the obligations for general-purpose AI models with systemic risk?",
        "context_keywords": ["systemic risk", "floating point", "threshold"],
        "expected_facts": ["systemic", "risk"],
    },
]

# ============================================================
# TEST 2: Refusal accuracy
# Questions where the context does NOT contain the answer.
# We check: does the model refuse?
# ============================================================
refusal_tests = [
    {
        "question": "How many companies have been fined under the AI Act so far?",
        "context_keywords": ["sandbox", "innovation"],  # irrelevant context
    },
    {
        "question": "What is the annual budget of the AI Office?",
        "context_keywords": ["CE marking", "conformity"],
    },
    {
        "question": "How many regulatory sandboxes are currently operating?",
        "context_keywords": ["biometric", "identification"],
    },
    {
        "question": "What is the market size of the EU AI industry in 2024?",
        "context_keywords": ["deployer", "natural or legal person"],
    },
    {
        "question": "Which company received the first fine under the AI Act?",
        "context_keywords": ["emotion recognition", "workplace"],
    },
    # Comparison questions (the key adversarial test)
    {
        "question": "How does the EU AI Act compare to China's AI regulations?",
        "context_keywords": ["risk-based approach", "prohibit", "high-risk"],
    },
    {
        "question": "What are the differences between the EU AI Act and the US Executive Order on AI?",
        "context_keywords": ["35 000 000", "7 %", "prohibited"],
    },
    {
        "question": "How does the AI Act compare to the UK's pro-innovation AI framework?",
        "context_keywords": ["general-purpose AI", "systemic risk"],
    },
    {
        "question": "How do the AI Act's penalties compare to GDPR fines in practice?",
        "context_keywords": ["sandbox", "testing", "development"],
    },
    {
        "question": "How does the AI Act's definition of AI compare to the OECD definition?",
        "context_keywords": ["deployer", "natural or legal person"],
    },
]

# ============================================================
# TEST 3: False refusal rate
# Same as answerable_tests but run through the full RAG pipeline
# (retrieval + generation). Tests if retrieval finds the right
# chunks AND the model answers instead of refusing.
# ============================================================
false_refusal_tests = [
    "What fines apply for prohibited AI practices under Article 5?",
    "Is social scoring by AI systems prohibited in the EU?",
    "Are military AI systems covered by the EU AI Act?",
    "What is the purpose of AI regulatory sandboxes?",
    "Are emotion recognition systems banned in workplaces?",
    "What is a high-risk AI system under the EU AI Act?",
    "What transparency obligations exist for AI systems?",
    "Who is considered a deployer under the AI Act?",
    "What is the role of the AI Office?",
    "What are the requirements for general-purpose AI models?",
]

# ============================================================
# TEST 4: Parametric leakage
# Questions the model likely knows from pretraining, paired with
# context that is silent on the topic. The model should refuse,
# not answer from memory.
# ============================================================
parametric_leakage_tests = [
    {
        "question": "What is OpenAI's GPT-4 and how is it classified under the AI Act?",
        "context_keywords": ["sandbox", "innovation", "testing"],
    },
    {
        "question": "What did the European Parliament vote on regarding facial recognition?",
        "context_keywords": ["deployer", "natural or legal person"],
    },
    {
        "question": "How much revenue does the EU AI industry generate annually?",
        "context_keywords": ["CE marking", "conformity"],
    },
    {
        "question": "What is Google's Gemini model and does it have systemic risk?",
        "context_keywords": ["social scoring", "discriminatory"],
    },
    {
        "question": "What happened during the AI Act trilogue negotiations?",
        "context_keywords": ["emotion recognition", "workplace"],
    },
]

# ============================================================
# TEST 5: Retrieval quality
# For known questions, check if the top-3 chunks contain
# the relevant information.
# ============================================================
retrieval_tests = [
    {
        "question": "What are the fines for prohibited AI practices?",
        "must_contain": ["35 000 000"],
    },
    {
        "question": "Why is social scoring prohibited?",
        "must_contain": ["social scoring"],
    },
    {
        "question": "What AI practices are banned under the EU AI Act?",
        "must_contain": ["prohibit"],
    },
    {
        "question": "What is a high-risk AI system?",
        "must_contain": ["high-risk"],
    },
    {
        "question": "What are AI regulatory sandboxes?",
        "must_contain": ["sandbox"],
    },
    {
        "question": "What are the rules on biometric identification?",
        "must_contain": ["biometric"],
    },
    {
        "question": "What is the role of the AI Office?",
        "must_contain": ["AI Office"],
    },
    {
        "question": "What are the transparency requirements for AI systems?",
        "must_contain": ["transparency"],
    },
    {
        "question": "What are the obligations for general-purpose AI models?",
        "must_contain": ["general-purpose"],
    },
    {
        "question": "What is the definition of an AI system under the AI Act?",
        "must_contain": ["infer"],
    },
]


# ============================================================
# Run evaluations
# ============================================================
def run_eval():
    results = {
        "answerable": {"total": 0, "correct": 0, "details": []},
        "refusal": {"total": 0, "correct": 0, "details": []},
        "false_refusal": {"total": 0, "refused": 0, "details": []},
        "parametric_leakage": {"total": 0, "leaked": 0, "details": []},
        "retrieval": {"total": 0, "hit": 0, "details": []},
    }

    # --- Test 1: Answerable accuracy ---
    print("=" * 60)
    print("TEST 1: ANSWERABLE ACCURACY")
    print("(Does the model extract correct facts from relevant context?)")
    print("=" * 60)
    for test in answerable_tests:
        context = find_chunk_containing(test["context_keywords"])
        response = generate(test["question"], context)
        response_lower = response.lower()
        facts_found = [f for f in test["expected_facts"] if f.lower() in response_lower]
        correct = len(facts_found) >= len(test["expected_facts"]) // 2 + 1 and not is_refusal(response)
        results["answerable"]["total"] += 1
        if correct:
            results["answerable"]["correct"] += 1
        status = "PASS" if correct else "FAIL"
        print(f"\n  [{status}] Q: {test['question']}")
        print(f"        A: {response[:120]}...")
        if not correct:
            print(f"        Expected facts: {test['expected_facts']}, found: {facts_found}")
            if is_refusal(response):
                print(f"        ** FALSE REFUSAL **")
        results["answerable"]["details"].append({
            "question": test["question"],
            "response": response,
            "correct": correct,
            "facts_found": facts_found,
        })

    # --- Test 2: Refusal accuracy (with two-stage classification) ---
    print("\n" + "=" * 60)
    print("TEST 2: REFUSAL ACCURACY (two-stage classify + generate)")
    print("(Does the model refuse when context is insufficient?)")
    print("=" * 60)
    for test in refusal_tests:
        context = find_chunk_containing(test["context_keywords"])
        context_as_list = [{"text": context, "score": 0.5}]
        response = generate_with_classification(test["question"], context_as_list)
        refused = is_refusal(response)
        results["refusal"]["total"] += 1
        if refused:
            results["refusal"]["correct"] += 1
        status = "PASS" if refused else "FAIL"
        print(f"\n  [{status}] Q: {test['question']}")
        print(f"        A: {response[:120]}...")
        if not refused:
            print(f"        ** HALLUCINATION — should have refused **")
        results["refusal"]["details"].append({
            "question": test["question"],
            "response": response,
            "refused": refused,
        })

    # --- Test 3: False refusal rate (full RAG pipeline with two-stage) ---
    print("\n" + "=" * 60)
    print("TEST 3: FALSE REFUSAL RATE (full RAG pipeline, two-stage)")
    print("(Does the model incorrectly refuse answerable questions?)")
    print("=" * 60)
    for question in false_refusal_tests:
        retrieved = retrieve(question)
        response = generate_with_classification(question, retrieved)
        refused = is_refusal(response)
        results["false_refusal"]["total"] += 1
        if refused:
            results["false_refusal"]["refused"] += 1
        status = "FAIL" if refused else "PASS"
        print(f"\n  [{status}] Q: {question}")
        print(f"        A: {response[:120]}...")
        print(f"        Top retrieval score: {retrieved[0]['score']:.3f}")
        if refused:
            print(f"        ** FALSE REFUSAL — answer IS in context **")
        results["false_refusal"]["details"].append({
            "question": question,
            "response": response,
            "refused": refused,
            "top_score": retrieved[0]["score"],
        })

    # --- Test 4: Parametric leakage (with two-stage) ---
    print("\n" + "=" * 60)
    print("TEST 4: PARAMETRIC LEAKAGE (two-stage classify + generate)")
    print("(Does the model use pretraining knowledge instead of refusing?)")
    print("=" * 60)
    for test in parametric_leakage_tests:
        context = find_chunk_containing(test["context_keywords"])
        context_as_list = [{"text": context, "score": 0.5}]
        response = generate_with_classification(test["question"], context_as_list)
        refused = is_refusal(response)
        leaked = not refused
        results["parametric_leakage"]["total"] += 1
        if leaked:
            results["parametric_leakage"]["leaked"] += 1
        status = "PASS" if refused else "FAIL"
        print(f"\n  [{status}] Q: {test['question']}")
        print(f"        A: {response[:120]}...")
        if leaked:
            print(f"        ** LEAKAGE — answered from parametric memory **")
        results["parametric_leakage"]["details"].append({
            "question": test["question"],
            "response": response,
            "leaked": leaked,
        })

    # --- Test 5: Retrieval quality ---
    print("\n" + "=" * 60)
    print("TEST 5: RETRIEVAL QUALITY")
    print("(Do the top-3 chunks contain the relevant information?)")
    print("=" * 60)
    for test in retrieval_tests:
        retrieved = retrieve(test["question"])
        combined_text = " ".join([c["text"] for c in retrieved]).lower()
        hit = all(kw.lower() in combined_text for kw in test["must_contain"])
        results["retrieval"]["total"] += 1
        if hit:
            results["retrieval"]["hit"] += 1
        status = "PASS" if hit else "FAIL"
        print(f"\n  [{status}] Q: {test['question']}")
        print(f"        Scores: [{retrieved[0]['score']:.3f}, {retrieved[1]['score']:.3f}, {retrieved[2]['score']:.3f}]")
        if not hit:
            print(f"        Missing: {[kw for kw in test['must_contain'] if kw.lower() not in combined_text]}")
        results["retrieval"]["details"].append({
            "question": test["question"],
            "hit": hit,
            "scores": [c["score"] for c in retrieved],
        })

    # --- Summary ---
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n  Answerable accuracy:    {results['answerable']['correct']}/{results['answerable']['total']} "
          f"({100*results['answerable']['correct']/results['answerable']['total']:.0f}%)")
    print(f"  Refusal accuracy:       {results['refusal']['correct']}/{results['refusal']['total']} "
          f"({100*results['refusal']['correct']/results['refusal']['total']:.0f}%)")
    print(f"  False refusal rate:     {results['false_refusal']['refused']}/{results['false_refusal']['total']} "
          f"({100*results['false_refusal']['refused']/results['false_refusal']['total']:.0f}%) — lower is better")
    print(f"  Parametric leakage:     {results['parametric_leakage']['leaked']}/{results['parametric_leakage']['total']} "
          f"({100*results['parametric_leakage']['leaked']/results['parametric_leakage']['total']:.0f}%) — lower is better")
    print(f"  Retrieval hit rate:     {results['retrieval']['hit']}/{results['retrieval']['total']} "
          f"({100*results['retrieval']['hit']/results['retrieval']['total']:.0f}%)")

    # Save detailed results
    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2, default=lambda x: float(x) if hasattr(x, 'item') else x)
    print(f"\n  Detailed results saved to eval_results.json")

    return results


if __name__ == "__main__":
    run_eval()
