# Seq2Seq QA Chatbot — Architecture Overview

This document explains the architecture of the **Seq2Seq Question Answering Chatbot** implemented in PyTorch.

---

## 1️⃣ Overview

The chatbot uses a **Sequence-to-Sequence (Seq2Seq) model** to generate answers to questions from a dataset.  
It consists of three main components:

1. **Preprocessing & Vocabulary**
2. **Encoder**
3. **Decoder**
4. **Seq2Seq Wrapper & Training Loop**

The system is designed for educational and research purposes and demonstrates **core NLP sequence modeling principles**.

---

## 2️⃣ Data Flow

```text
User Question
      │
      ▼
 Text Preprocessing & Tokenization
      │
      ▼
 Numerical Encoding (word2index)
      │
      ▼
   Encoder (GRU)
      │ Hidden State
      ▼
   Decoder (GRU)
      │
      ▼
Generated Answer (tokens → text)