# Seq2Seq Question Answering Chatbot (PyTorch)

This project implements a **Sequence-to-Sequence (Seq2Seq) Question Answering chatbot** using PyTorch.  
The system follows an **Encoder–Decoder architecture with GRU units** and applies **teacher forcing** during training to improve convergence and generation quality.

The chatbot learns mappings between questions and answers from a custom dataset and can generate responses for unseen questions.

---

## 📋 Overview

This notebook provides a complete pipeline for building a neural QA chatbot:

- Text preprocessing and tokenization
- Vocabulary construction with special tokens
- Dataset preparation and dynamic padding
- Encoder–Decoder neural architecture
- Training with teacher forcing
- Autoregressive inference generation

The implementation is designed for **educational and research purposes**, demonstrating how modern conversational models are built from scratch.

---

## 🛠 Requirements

### Software
- Python 3.x
- PyTorch
- Pandas
- Jupyter Notebook (optional but recommended)

### Hardware
- CPU (works fine)
- GPU with CUDA (recommended for faster training)

### Install dependencies

```bash
pip install torch pandas

📁 Dataset Format

The model expects a CSV file named QNAS.csv with two columns:

question	answer
What is the capital of France?	Paris
Who wrote To Kill a Mockingbird?	Harper Lee

Notes:

Answers can be single-word or multi-word

Larger datasets improve response quality

Balanced question-answer pairs produce better learning

🏗 Model Architecture
1️⃣ Preprocessing

Tokenization

Lowercasing

Punctuation removal

Whitespace token splitting

Vocabulary
Includes special tokens:

Token	Purpose
<PAD>	Padding sequences
<UNK>	Unknown tokens
<SOS>	Start of answer sequence
<EOS>	End of answer sequence

Dataset Pipeline

Custom Dataset class

Dynamic padding using pad_sequence

Batch loading via DataLoader

2️⃣ Encoder

The encoder converts the question into a dense semantic representation.

Components

Embedding Layer (128-dim)

GRU recurrent layer (256 hidden units)

Output

Final hidden state representing question context

3️⃣ Decoder

The decoder generates the answer token-by-token.

Components

Embedding Layer (128-dim)

GRU recurrent layer (256 hidden units)

Fully connected projection layer → vocabulary distribution

Generation Process

<SOS> → token1 → token2 → … → <EOS>
4️⃣ Seq2Seq Wrapper

Connects encoder and decoder and handles training dynamics.

Key features

Hidden state transfer from encoder to decoder

Teacher forcing (0.3 probability)

Step-wise token generation

⚙️ Hyperparameters
Parameter	Value
Embedding size	128
Hidden size	256
Batch size	16
Learning rate	0.001
Optimizer	Adam
Loss	CrossEntropy (PAD ignored)
Epochs	30
Teacher forcing	0.3
🚀 Usage
▶ Training

Training runs automatically in the notebook:

epochs = 30
for e in range(epochs):
    model.train()
    # training steps
    print(f"Epoch {e+1} Loss {total:.3f}")

Loss typically decreases steadily across epochs.

💬 Inference

To generate an answer:

generate("what is capital of france")

Features

Autoregressive decoding

Early EOS stopping

Minimum length control

Maximum generation length

📈 Example Training Progress
Epoch	Loss
1	32.701
10	12.120
20	4.205
30	0.569
📊 Limitations

Performance depends heavily on dataset size

No attention mechanism (future improvement)

Limited generalization outside training domain

Vocabulary-based model (no subword encoding)

🔮 Future Improvements

Attention mechanism integration

Transformer architecture upgrade

Beam search decoding

RAG (Retrieval Augmented Generation)

Subword tokenization (BPE)

Deployment via FastAPI + Next.js

Vector database integration

🎓 Learning Outcomes

Neural sequence modeling fundamentals

Encoder–decoder architectures

Teacher forcing dynamics

Autoregressive generation

NLP preprocessing pipelines

Deep learning training loops

👨‍💻 Author

Vishal Singh
AI & Full-Stack Developer
Hackathon enthusiast | ML practitioner | System builder