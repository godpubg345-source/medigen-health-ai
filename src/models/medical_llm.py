"""
MediGen: Industry-Grade Medical LLM with LoRA Fine-Tuning
Supports: TinyLlama, Phi-2, Mistral, BioGPT
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

class MedicalLLM:
    """
    Medical Language Model with LoRA adapters for efficient fine-tuning.
    Uses 4-bit quantization to fit on consumer GPUs (8GB VRAM).
    """
    SUPPORTED_MODELS = {
        "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "phi2": "microsoft/phi-2",
        "biogpt": "microsoft/biogpt",
        "mistral": "mistralai/Mistral-7B-Instruct-v0.2"
    }
    
    def __init__(self, model_name="tinyllama", load_in_4bit=True):
        self.model_id = self.SUPPORTED_MODELS.get(model_name, model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 4-bit Quantization Config (Industry Standard for Memory Efficiency)
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        ) if load_in_4bit else None
        
        self.model = None
        self.tokenizer = None
        self.peft_model = None
        
    def load_base_model(self):
        """Load the base model with quantization."""
        print(f"Loading {self.model_id}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=self.bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        print("Base model loaded successfully!")
        return self
        
    def apply_lora(self, r=16, alpha=32, dropout=0.05, target_modules=None):
        """
        Apply LoRA adapters for efficient fine-tuning.
        Only trains ~0.1% of parameters!
        """
        if target_modules is None:
            # Default target modules for most transformer models
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            
        lora_config = LoraConfig(
            r=r,                          # Rank of adaptation matrices
            lora_alpha=alpha,             # Scaling factor
            target_modules=target_modules,
            lora_dropout=dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        self.peft_model = get_peft_model(self.model, lora_config)
        
        # Print trainable parameters
        trainable = sum(p.numel() for p in self.peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.peft_model.parameters())
        print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
        
        return self.peft_model
    
    def generate(self, prompt, max_new_tokens=256, temperature=0.7):
        """Generate response for a medical query."""
        model = self.peft_model if self.peft_model else self.model
        model.eval()
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response[len(prompt):].strip()
    
    def save_adapter(self, path="checkpoints/medigen_lora"):
        """Save only the LoRA adapter weights (very small ~50MB)."""
        if self.peft_model:
            self.peft_model.save_pretrained(path)
            print(f"LoRA adapter saved to {path}")
            
    def load_adapter(self, path="checkpoints/medigen_lora"):
        """Load a trained LoRA adapter."""
        from peft import PeftModel
        self.peft_model = PeftModel.from_pretrained(self.model, path)
        print(f"LoRA adapter loaded from {path}")
