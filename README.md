# 🏥 MediGen: Generative AI for Personalized Medicine

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-green)
![License](https://img.shields.io/badge/License-MIT-green)

**MediGen** is an industry-grade Medical AI system that combines **Large Language Models**, **Knowledge Graphs**, and **Safety Guardrails** to provide reliable medical information.

> *"AI that knows what it doesn't know."*

---

## 🌟 Features

| Feature | Description |
|---------|-------------|
| **🧠 Medical LLM** | LoRA fine-tuned TinyLlama/Phi-2 for medical QA |
| **💊 Drug Interaction Checker** | Detects dangerous drug combinations |
| **🩺 Symptom Analyzer** | Differential diagnosis with probability scores |
| **📚 Medical RAG** | Retrieval-Augmented Generation for accuracy |
| **🛡️ Safety Guardrails** | Emergency detection, harmful content filtering |
| **📊 Confidence Scoring** | Uncertainty quantification for trust |

---

## 🏗️ Architecture

```
User Query
    ↓
┌─────────────────────────────────────┐
│       MediGen Safety Layer          │
│  (Emergency Detection, Filtering)   │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│         Intent Detection            │
│  Drug? Symptom? General Medical?    │
└─────────────────────────────────────┘
    ↓
┌─────────┬─────────┬─────────────────┐
│ Drug DB │ Symptom │   RAG + LLM     │
│         │ Checker │                 │
└─────────┴─────────┴─────────────────┘
    ↓
┌─────────────────────────────────────┐
│       Confidence Scoring            │
│     + Disclaimer Injection          │
└─────────────────────────────────────┘
    ↓
Final Response
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Interactive Chatbot (No LLM required)
```bash
python -m src.inference.medical_chatbot
```

### 3. Train LoRA Adapter (Requires GPU)
```bash
python -m src.training.lora_trainer
```

---

## 💬 Example Queries

```
You: Can I take aspirin with warfarin?
MediGen: ⚠️ SEVERE - Increased bleeding risk...

You: I have headache and fever
MediGen: 🩺 Possible Conditions: Flu (80%), Migraine (70%)...

You: What is metformin used for?
MediGen: 💊 Metformin (Biguanide) - Uses: Type 2 Diabetes, PCOS...
```

---

## 📁 Project Structure

```
05-generative-medicine-ai/
├── src/
│   ├── models/          # LLM with LoRA
│   ├── knowledge/       # Drug DB, Symptom Checker, RAG
│   ├── safety/          # Guardrails, Emergency Detection
│   ├── inference/       # Chatbot Interface
│   └── training/        # LoRA Fine-tuning
├── checkpoints/         # Trained adapters
└── README.md
```

---

## ⚠️ Disclaimer

This is a research project for educational purposes. **NOT intended for actual medical use.** Always consult qualified healthcare professionals for medical advice.

## 📜 License
MIT License
