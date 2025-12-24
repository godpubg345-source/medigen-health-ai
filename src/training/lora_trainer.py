"""
LoRA Fine-Tuning for Medical LLM
Uses PEFT + 4-bit quantization for memory efficiency.
"""
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import TrainingArguments, Trainer
from tqdm import tqdm
import json
import os

class MedicalQADataset(Dataset):
    """
    Medical QA Dataset for fine-tuning.
    Format: Instruction -> Response
    """
    def __init__(self, data_path=None, tokenizer=None, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Sample medical QA data (In production: load from PubMedQA)
        self.data = [
            {"instruction": "What are the symptoms of diabetes?", 
             "response": "Common symptoms of diabetes include increased thirst, frequent urination, unexplained weight loss, fatigue, blurred vision, and slow-healing wounds."},
            {"instruction": "How is hypertension treated?",
             "response": "Hypertension is treated with lifestyle modifications (diet, exercise, stress management) and medications such as ACE inhibitors, ARBs, calcium channel blockers, or diuretics."},
            {"instruction": "What are the side effects of metformin?",
             "response": "Common side effects of metformin include nausea, diarrhea, stomach upset, and metallic taste. Rare but serious: lactic acidosis, especially with kidney problems."},
            {"instruction": "When should someone go to the ER for chest pain?",
             "response": "Seek emergency care if chest pain is severe, crushing, or radiating to arm/jaw; accompanied by shortness of breath, sweating, nausea; or lasts more than a few minutes."},
            {"instruction": "What is the difference between Type 1 and Type 2 diabetes?",
             "response": "Type 1 is autoimmune destruction of insulin-producing cells, typically childhood onset. Type 2 is insulin resistance, usually adult onset, associated with obesity and lifestyle."},
            {"instruction": "How do ACE inhibitors work?",
             "response": "ACE inhibitors block the angiotensin-converting enzyme, reducing angiotensin II production. This relaxes blood vessels, lowers blood pressure, and reduces heart workload."},
            {"instruction": "What are the warning signs of a stroke?",
             "response": "Remember FAST: Face drooping, Arm weakness, Speech difficulty, Time to call 911. Other signs include sudden confusion, vision problems, severe headache, and loss of balance."},
            {"instruction": "How is pneumonia diagnosed?",
             "response": "Pneumonia is diagnosed through chest X-ray, physical examination (lung sounds), blood tests (WBC count), pulse oximetry, and sometimes sputum culture or CT scan."}
        ]
        
        if data_path and os.path.exists(data_path):
            with open(data_path, 'r') as f:
                self.data = json.load(f)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Format as instruction-following prompt
        prompt = f"### Instruction:\n{item['instruction']}\n\n### Response:\n{item['response']}"
        
        if self.tokenizer:
            encoding = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_length,
                padding="max_length",
                return_tensors="pt"
            )
            return {
                "input_ids": encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
                "labels": encoding["input_ids"].squeeze()
            }
        return {"text": prompt}


def train_medical_lora(
    model_name="tinyllama",
    output_dir="checkpoints/medigen_lora",
    epochs=3,
    batch_size=4,
    learning_rate=2e-4
):
    """
    Fine-tune medical LLM with LoRA.
    """
    print("=" * 60)
    print("🏥 MediGen LoRA Training")
    print("=" * 60)
    
    # Check dependencies
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("Please install: pip install peft transformers bitsandbytes accelerate")
        return
    
    # Initialize model
    from ..models.medical_llm import MedicalLLM
    
    print(f"\n1. Loading base model: {model_name}")
    llm = MedicalLLM(model_name=model_name, load_in_4bit=True)
    llm.load_base_model()
    
    print("\n2. Applying LoRA adapters...")
    model = llm.apply_lora(r=16, alpha=32, dropout=0.05)
    
    print("\n3. Preparing dataset...")
    dataset = MedicalQADataset(tokenizer=llm.tokenizer)
    
    print("\n4. Setting up training...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        fp16=True,
        logging_steps=10,
        save_steps=100,
        warmup_steps=50,
        optim="paged_adamw_8bit"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset
    )
    
    print("\n5. Starting training...")
    trainer.train()
    
    print("\n6. Saving LoRA adapter...")
    model.save_pretrained(output_dir)
    llm.tokenizer.save_pretrained(output_dir)
    
    print(f"\n✅ Training complete! Adapter saved to: {output_dir}")
    return output_dir


if __name__ == "__main__":
    train_medical_lora()
