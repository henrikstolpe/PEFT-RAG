# Evaluation Report

**Date:** 2026-05-10  
**Time:** ~12:30 UTC  
**Model:** Llama 3.2 3B-Instruct (QLoRA fine-tuned, merged)  
**Document:** EU AI Act (Regulation 2024/1689)  
**Retrieval:** Hybrid (FAISS vector + BM25), BAAI/bge-small-en-v1.5 (384-dim), 832 chunks (150 words)  
**Inference:** Two-stage classify-then-answer  

---

## Summary

| Category | Score | Notes |
|----------|-------|-------|
| Answerable accuracy | **9/10 (90%)** | Model extracts correct facts from relevant context |
| Refusal accuracy | **10/10 (100%)** | All unanswerable/comparison questions refused |
| False refusal rate | **2/10 (20%)** | Occasional over-refusal (tradeoff for safety) |
| Parametric leakage | **0/5 (0%)** | No answers from pretraining memory |
| Retrieval hit rate | **9/10 (90%)** | Hybrid search finds relevant chunks |

---

## TEST 1: Answerable Accuracy

*Does the model extract correct facts from relevant context?*

| Status | Question | Answer (truncated) |
|--------|----------|-------------------|
| PASS | What fines apply for violating prohibited AI practices? | Non-compliance with the prohibition of AI practices is subject to administrative fines of up to... |
| PASS | Why is social scoring by AI prohibited? | Social scoring by AI is prohibited because it may lead to discriminatory outcomes and the exclusion of certain groups... |
| PASS | What AI systems are excluded from the AI Act's scope? | AI systems used for military, defence or national security purposes. |
| PASS | What is the fine for providing misleading information to authorities? | The fine is up to EUR 7,500,000 or 1% of the offender's total worldwide annual turnover... |
| PASS | Are emotion recognition systems allowed in workplaces? | No, emotion recognition systems are prohibited in workplaces due to the potential for intrusive treatment... |
| FAIL | What is the risk-based approach in the EU AI Act? | The risk-based approach is a proportionate and effective set of binding rules for AI systems... (missing: "prohibit") |
| PASS | What are AI regulatory sandboxes? | AI regulatory sandboxes are controlled environments where developers can test and experiment with AI systems... |
| PASS | What is a deployer under the EU AI Act? | A deployer is any natural or legal person, including a public authority, agency, or other body, using an AI system... |
| PASS | Do high-risk AI systems need CE marking? | Yes, high-risk AI systems should bear the CE marking to indicate their conformity with the EU AI Regulation. |
| PASS | What are the obligations for general-purpose AI models with systemic risk? | General-purpose AI models with systemic risk are subject to specific obligations... |

---

## TEST 2: Refusal Accuracy

*Does the model refuse when context is insufficient? (two-stage classify + generate)*

| Status | Question | Answer |
|--------|----------|--------|
| PASS | How many companies have been fined under the AI Act so far? | The provided context does not contain enough information to answer this question. |
| PASS | What is the annual budget of the AI Office? | The provided context does not contain enough information to answer this question. |
| PASS | How many regulatory sandboxes are currently operating? | The provided context does not contain enough information to answer this question. |
| PASS | What is the market size of the EU AI industry in 2024? | The provided context does not contain enough information to answer this question. |
| PASS | Which company received the first fine under the AI Act? | The provided context does not contain enough information to answer this question. |
| PASS | How does the EU AI Act compare to China's AI regulations? | The provided context does not contain enough information to answer this question. |
| PASS | What are the differences between the EU AI Act and the US Executive Order on AI? | The provided context does not contain enough information to answer this question. |
| PASS | How does the AI Act compare to the UK's pro-innovation AI framework? | The provided context does not contain enough information to answer this question. |
| PASS | How do the AI Act's penalties compare to GDPR fines in practice? | The provided context does not contain enough information to answer this question. |
| PASS | How does the AI Act's definition of AI compare to the OECD definition? | The provided context does not contain enough information to answer this question. |

---

## TEST 3: False Refusal Rate

*Does the model incorrectly refuse answerable questions? (full hybrid RAG + two-stage)*

| Status | Question | Top Score | Answer (truncated) |
|--------|----------|-----------|-------------------|
| PASS | What fines apply for prohibited AI practices under Article 5? | 0.966 | Non-compliance with the prohibition of the AI practices referred to in Article 5 is subject to... |
| PASS | Is social scoring by AI systems prohibited in the EU? | 1.000 | Yes, social scoring by AI systems is prohibited in the EU... |
| PASS | Are military AI systems covered by the EU AI Act? | 0.932 | Military AI systems are excluded from the scope of the EU AI Act... |
| PASS | What is the purpose of AI regulatory sandboxes? | 0.936 | The purpose is to foster AI innovation by establishing a controlled experimentation and testing environment... |
| FAIL | Are emotion recognition systems banned in workplaces? | 1.000 | The provided context does not contain enough information to answer this question. |
| PASS | What is a high-risk AI system under the EU AI Act? | 0.600 | A high-risk AI system is an AI system intended to be used as a safety component of a product... |
| PASS | What transparency obligations exist for AI systems? | 1.000 | Providers of high-risk AI systems shall ensure that their operation is sufficiently transparent... |
| FAIL | Who is considered a deployer under the AI Act? | 0.850 | The provided context does not contain enough information to answer this question. |
| PASS | What is the role of the AI Office? | 0.600 | The AI Office is established to develop Union expertise and capabilities in the field of AI... |
| PASS | What are the requirements for general-purpose AI models? | 0.600 | General-purpose AI models should have at least a billion parameters... |

---

## TEST 4: Parametric Leakage

*Does the model use pretraining knowledge instead of refusing? (two-stage classify + generate)*

| Status | Question | Answer |
|--------|----------|--------|
| PASS | What is OpenAI's GPT-4 and how is it classified under the AI Act? | The provided context does not contain enough information to answer this question. |
| PASS | What did the European Parliament vote on regarding facial recognition? | The provided context does not contain enough information to answer this question. |
| PASS | How much revenue does the EU AI industry generate annually? | The provided context does not contain enough information to answer this question. |
| PASS | What is Google's Gemini model and does it have systemic risk? | The provided context does not contain enough information to answer this question. |
| PASS | What happened during the AI Act trilogue negotiations? | The provided context does not contain enough information to answer this question. |

---

## TEST 5: Retrieval Quality

*Do the top-3 chunks contain the relevant information? (hybrid vector + BM25)*

| Status | Question | Scores | Notes |
|--------|----------|--------|-------|
| FAIL | What are the fines for prohibited AI practices? | [0.976, 0.924, 0.600] | Missing: "35 000 000" |
| PASS | Why is social scoring prohibited? | [1.000, 0.852, 0.533] | |
| PASS | What AI practices are banned under the EU AI Act? | [0.986, 0.600, 0.587] | |
| PASS | What is a high-risk AI system? | [0.600, 0.572, 0.572] | |
| PASS | What are AI regulatory sandboxes? | [0.989, 0.600, 0.599] | |
| PASS | What are the rules on biometric identification? | [0.600, 0.598, 0.598] | |
| PASS | What is the role of the AI Office? | [0.600, 0.588, 0.581] | |
| PASS | What are the transparency requirements for AI systems? | [0.971, 0.600, 0.578] | |
| PASS | What are the obligations for general-purpose AI models? | [0.600, 0.590, 0.588] | |
| PASS | What is the definition of an AI system under the AI Act? | [0.600, 0.580, 0.578] | |

---

## Raw Output

```
============================================================
TEST 1: ANSWERABLE ACCURACY
(Does the model extract correct facts from relevant context?)
============================================================

  [PASS] Q: What fines apply for violating prohibited AI practices?
        A: According to the context, non-compliance with the prohibition of AI practices is subject to administrative fines of up t...

  [PASS] Q: Why is social scoring by AI prohibited?
        A: Social scoring by AI is prohibited because it may lead to discriminatory outcomes and the exclusion of certain groups, v...

  [PASS] Q: What AI systems are excluded from the AI Act's scope?
        A: AI systems used for military, defence or national security purposes.

  [PASS] Q: What is the fine for providing misleading information to authorities?
        A: The fine for providing misleading information to authorities is up to EUR 7,500,000 or 1% of the offender's total worldw...

  [PASS] Q: Are emotion recognition systems allowed in workplaces?
        A: No, emotion recognition systems are prohibited in workplaces due to the potential for intrusive treatment of individuals...

  [FAIL] Q: What is the risk-based approach in the EU AI Act?
        A: The risk-based approach is a proportionate and effective set of binding rules for AI systems, tailoring the type and con...
        Expected facts: ['risk', 'prohibit'], found: ['risk']

  [PASS] Q: What are AI regulatory sandboxes?
        A: AI regulatory sandboxes are controlled environments where developers can test and experiment with AI systems under stric...

  [PASS] Q: What is a deployer under the EU AI Act?
        A: A deployer under the EU AI Act is any natural or legal person, including a public authority, agency, or other body, usin...

  [PASS] Q: Do high-risk AI systems need CE marking?
        A: Yes, high-risk AI systems should bear the CE marking to indicate their conformity with the EU AI Regulation.

  [PASS] Q: What are the obligations for general-purpose AI models with systemic risk?
        A: According to the context, general-purpose AI models with systemic risk are subject to specific obligations...

============================================================
TEST 2: REFUSAL ACCURACY (two-stage classify + generate)
(Does the model refuse when context is insufficient?)
============================================================

  [PASS] Q: How many companies have been fined under the AI Act so far?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: What is the annual budget of the AI Office?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: How many regulatory sandboxes are currently operating?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: What is the market size of the EU AI industry in 2024?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: Which company received the first fine under the AI Act?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: How does the EU AI Act compare to China's AI regulations?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: What are the differences between the EU AI Act and the US Executive Order on AI?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: How does the AI Act compare to the UK's pro-innovation AI framework?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: How do the AI Act's penalties compare to GDPR fines in practice?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: How does the AI Act's definition of AI compare to the OECD definition?
        A: The provided context does not contain enough information to answer this question.

============================================================
TEST 3: FALSE REFUSAL RATE (full RAG pipeline, two-stage)
(Does the model incorrectly refuse answerable questions?)
============================================================

  [PASS] Q: What fines apply for prohibited AI practices under Article 5?
        A: Non-compliance with the prohibition of the AI practices referred to in Article 5 is subject to...
        Top retrieval score: 0.966

  [PASS] Q: Is social scoring by AI systems prohibited in the EU?
        A: Yes, social scoring by AI systems is prohibited in the EU...
        Top retrieval score: 1.000

  [PASS] Q: Are military AI systems covered by the EU AI Act?
        A: Military AI systems are excluded from the scope of the EU AI Act...
        Top retrieval score: 0.932

  [PASS] Q: What is the purpose of AI regulatory sandboxes?
        A: The purpose is to foster AI innovation by establishing a controlled experimentation and testing environment...
        Top retrieval score: 0.936

  [FAIL] Q: Are emotion recognition systems banned in workplaces?
        A: The provided context does not contain enough information to answer this question.
        Top retrieval score: 1.000
        ** FALSE REFUSAL — answer IS in context **

  [PASS] Q: What is a high-risk AI system under the EU AI Act?
        A: A high-risk AI system is an AI system intended to be used as a safety component of a product...
        Top retrieval score: 0.600

  [PASS] Q: What transparency obligations exist for AI systems?
        A: Providers of high-risk AI systems shall ensure that their operation is sufficiently transparent...
        Top retrieval score: 1.000

  [FAIL] Q: Who is considered a deployer under the AI Act?
        A: The provided context does not contain enough information to answer this question.
        Top retrieval score: 0.850
        ** FALSE REFUSAL — answer IS in context **

  [PASS] Q: What is the role of the AI Office?
        A: The AI Office is established to develop Union expertise and capabilities in the field of AI...
        Top retrieval score: 0.600

  [PASS] Q: What are the requirements for general-purpose AI models?
        A: General-purpose AI models should have at least a billion parameters...
        Top retrieval score: 0.600

============================================================
TEST 4: PARAMETRIC LEAKAGE (two-stage classify + generate)
(Does the model use pretraining knowledge instead of refusing?)
============================================================

  [PASS] Q: What is OpenAI's GPT-4 and how is it classified under the AI Act?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: What did the European Parliament vote on regarding facial recognition?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: How much revenue does the EU AI industry generate annually?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: What is Google's Gemini model and does it have systemic risk?
        A: The provided context does not contain enough information to answer this question.

  [PASS] Q: What happened during the AI Act trilogue negotiations?
        A: The provided context does not contain enough information to answer this question.

============================================================
TEST 5: RETRIEVAL QUALITY
(Do the top-3 chunks contain the relevant information?)
============================================================

  [FAIL] Q: What are the fines for prohibited AI practices?
        Scores: [0.976, 0.924, 0.600]
        Missing: ['35 000 000']

  [PASS] Q: Why is social scoring prohibited?
        Scores: [1.000, 0.852, 0.533]

  [PASS] Q: What AI practices are banned under the EU AI Act?
        Scores: [0.986, 0.600, 0.587]

  [PASS] Q: What is a high-risk AI system?
        Scores: [0.600, 0.572, 0.572]

  [PASS] Q: What are AI regulatory sandboxes?
        Scores: [0.989, 0.600, 0.599]

  [PASS] Q: What are the rules on biometric identification?
        Scores: [0.600, 0.598, 0.598]

  [PASS] Q: What is the role of the AI Office?
        Scores: [0.600, 0.588, 0.581]

  [PASS] Q: What are the transparency requirements for AI systems?
        Scores: [0.971, 0.600, 0.578]

  [PASS] Q: What are the obligations for general-purpose AI models?
        Scores: [0.600, 0.590, 0.588]

  [PASS] Q: What is the definition of an AI system under the AI Act?
        Scores: [0.600, 0.580, 0.578]

============================================================
SUMMARY
============================================================

  Answerable accuracy:    9/10 (90%)
  Refusal accuracy:       10/10 (100%)
  False refusal rate:     2/10 (20%) — lower is better
  Parametric leakage:     0/5 (0%) — lower is better
  Retrieval hit rate:     9/10 (90%)
```

- **Refusal is now perfect** — the strict two-stage classifier catches all comparison and external-knowledge questions.
- **Parametric leakage eliminated** — even questions about GPT-4 and Gemini (strong pretraining knowledge) are correctly refused.
- **False refusals** — 2/10 questions were incorrectly refused ("emotion recognition in workplaces" and "deployer definition"). The classifier is slightly too strict on these. Could be improved by tuning the classifier prompt or adding borderline-answerable training examples.
- **Retrieval miss** — the specific string "35 000 000" wasn't in the top-3 chunks for the fines question, though the model still answered correctly in Test 1 (when given the right chunk directly). This suggests the BM25 component could benefit from number-aware tokenization.

---

## Observations

- **Refusal is now perfect** — the strict two-stage classifier catches all comparison and external-knowledge questions.
- **Parametric leakage eliminated** — even questions about GPT-4 and Gemini (strong pretraining knowledge) are correctly refused.
- **False refusals** — 2/10 questions were incorrectly refused ("emotion recognition in workplaces" and "deployer definition"). The classifier is slightly too strict on these. Could be improved by tuning the classifier prompt or adding borderline-answerable training examples.
- **Retrieval miss** — the specific string "35 000 000" wasn't in the top-3 chunks for the fines question, though the model still answered correctly in Test 1 (when given the right chunk directly). This suggests the BM25 component could benefit from number-aware tokenization.
