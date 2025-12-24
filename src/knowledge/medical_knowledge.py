import json
from typing import List, Dict

class DrugDatabase:
    """
    Drug interaction and information database.
    In production, this would connect to RxNorm, DrugBank, or similar APIs.
    """
    # Sample drug data (In production: load from API or large JSON)
    DRUGS = {
        "aspirin": {
            "class": "NSAID",
            "uses": ["Pain relief", "Fever reduction", "Anti-inflammatory", "Blood thinner"],
            "side_effects": ["Stomach upset", "Bleeding risk", "Allergic reactions"],
            "contraindications": ["Bleeding disorders", "Peptic ulcer", "Children under 16"],
            "interactions": {
                "warfarin": "SEVERE - Increased bleeding risk",
                "ibuprofen": "MODERATE - Reduced aspirin efficacy",
                "methotrexate": "SEVERE - Increased methotrexate toxicity"
            }
        },
        "metformin": {
            "class": "Biguanide",
            "uses": ["Type 2 Diabetes", "PCOS", "Weight management"],
            "side_effects": ["Nausea", "Diarrhea", "Lactic acidosis (rare)"],
            "contraindications": ["Kidney disease", "Liver disease", "Heart failure"],
            "interactions": {
                "contrast_dye": "SEVERE - Risk of lactic acidosis",
                "alcohol": "MODERATE - Hypoglycemia risk",
                "diuretics": "MODERATE - May affect blood sugar"
            }
        },
        "lisinopril": {
            "class": "ACE Inhibitor",
            "uses": ["Hypertension", "Heart failure", "Kidney protection"],
            "side_effects": ["Dry cough", "Dizziness", "Hyperkalemia"],
            "contraindications": ["Pregnancy", "Angioedema history", "Bilateral renal artery stenosis"],
            "interactions": {
                "potassium": "SEVERE - Hyperkalemia risk",
                "nsaids": "MODERATE - Reduced efficacy",
                "lithium": "MODERATE - Increased lithium levels"
            }
        },
        "warfarin": {
            "class": "Anticoagulant",
            "uses": ["Blood clot prevention", "Atrial fibrillation", "DVT treatment"],
            "side_effects": ["Bleeding", "Bruising", "Hair loss"],
            "contraindications": ["Active bleeding", "Pregnancy", "Severe hypertension"],
            "interactions": {
                "aspirin": "SEVERE - Increased bleeding",
                "vitamin_k": "MODERATE - Reduced warfarin effect",
                "antibiotics": "MODERATE - Variable effect on INR"
            }
        }
    }
    
    def get_drug_info(self, drug_name: str) -> Dict:
        """Get comprehensive drug information."""
        drug = drug_name.lower().strip()
        if drug in self.DRUGS:
            return {"drug": drug, **self.DRUGS[drug]}
        return {"error": f"Drug '{drug_name}' not found in database"}
    
    def check_interaction(self, drug1: str, drug2: str) -> Dict:
        """Check interaction between two drugs."""
        d1, d2 = drug1.lower().strip(), drug2.lower().strip()
        
        # Check both directions
        if d1 in self.DRUGS and d2 in self.DRUGS.get(d1, {}).get("interactions", {}):
            severity = self.DRUGS[d1]["interactions"][d2]
            return {"drug1": d1, "drug2": d2, "interaction": severity, "found": True}
        elif d2 in self.DRUGS and d1 in self.DRUGS.get(d2, {}).get("interactions", {}):
            severity = self.DRUGS[d2]["interactions"][d1]
            return {"drug1": d1, "drug2": d2, "interaction": severity, "found": True}
        
        return {"drug1": d1, "drug2": d2, "interaction": "No known interaction", "found": False}


class SymptomChecker:
    """
    Rule-based symptom checker with differential diagnosis.
    Uses Bayesian-like scoring for probability estimation.
    """
    # Symptom-Disease mapping with weights
    SYMPTOM_DISEASE_MAP = {
        "headache": {
            "migraine": 0.7, "tension_headache": 0.8, "sinusitis": 0.5, 
            "hypertension": 0.3, "brain_tumor": 0.1, "meningitis": 0.4
        },
        "fever": {
            "flu": 0.8, "covid19": 0.7, "bacterial_infection": 0.6,
            "malaria": 0.5, "meningitis": 0.6, "typhoid": 0.5
        },
        "cough": {
            "common_cold": 0.8, "flu": 0.7, "covid19": 0.6,
            "asthma": 0.5, "pneumonia": 0.4, "tuberculosis": 0.3
        },
        "chest_pain": {
            "angina": 0.6, "heart_attack": 0.4, "gerd": 0.5,
            "anxiety": 0.4, "pneumonia": 0.3, "pulmonary_embolism": 0.2
        },
        "fatigue": {
            "anemia": 0.6, "depression": 0.5, "thyroid_disorder": 0.5,
            "diabetes": 0.4, "sleep_apnea": 0.4, "chronic_fatigue": 0.3
        },
        "shortness_of_breath": {
            "asthma": 0.7, "copd": 0.5, "heart_failure": 0.4,
            "pneumonia": 0.5, "anxiety": 0.4, "pulmonary_embolism": 0.3
        },
        "nausea": {
            "gastritis": 0.6, "food_poisoning": 0.7, "pregnancy": 0.5,
            "migraine": 0.4, "appendicitis": 0.3, "vertigo": 0.4
        }
    }
    
    DISEASE_INFO = {
        "migraine": {"severity": "moderate", "specialist": "Neurologist", "urgent": False},
        "heart_attack": {"severity": "critical", "specialist": "Cardiologist", "urgent": True},
        "meningitis": {"severity": "critical", "specialist": "Neurologist", "urgent": True},
        "pneumonia": {"severity": "high", "specialist": "Pulmonologist", "urgent": True},
        "diabetes": {"severity": "moderate", "specialist": "Endocrinologist", "urgent": False},
        "covid19": {"severity": "variable", "specialist": "Infectious Disease", "urgent": True}
    }
    
    def analyze_symptoms(self, symptoms: List[str]) -> Dict:
        """Analyze symptoms and return differential diagnosis."""
        disease_scores = {}
        
        for symptom in symptoms:
            symptom = symptom.lower().strip().replace(" ", "_")
            if symptom in self.SYMPTOM_DISEASE_MAP:
                for disease, weight in self.SYMPTOM_DISEASE_MAP[symptom].items():
                    disease_scores[disease] = disease_scores.get(disease, 0) + weight
        
        if not disease_scores:
            return {"error": "No matching conditions found", "symptoms": symptoms}
        
        # Normalize and sort
        max_score = max(disease_scores.values())
        results = []
        for disease, score in sorted(disease_scores.items(), key=lambda x: -x[1])[:5]:
            probability = min(score / max_score * 100, 99)  # Cap at 99% (never 100% certain)
            info = self.DISEASE_INFO.get(disease, {"severity": "unknown", "specialist": "GP", "urgent": False})
            results.append({
                "condition": disease.replace("_", " ").title(),
                "probability": f"{probability:.1f}%",
                **info
            })
        
        # Check for urgent conditions
        urgent = any(r["urgent"] for r in results[:3])
        
        return {
            "symptoms": symptoms,
            "differential_diagnosis": results,
            "urgent_care_needed": urgent,
            "disclaimer": "This is not a medical diagnosis. Please consult a healthcare professional."
        }


class MedicalKnowledgeRAG:
    """
    Retrieval-Augmented Generation for Medical Knowledge.
    In production, use FAISS or Pinecone for vector search.
    """
    # Sample medical knowledge base
    KNOWLEDGE_BASE = [
        {
            "topic": "Diabetes Management",
            "content": "Type 2 diabetes management includes lifestyle modifications (diet, exercise), oral medications (metformin), and injectable therapies (insulin, GLP-1 agonists). Target HbA1c is typically <7%."
        },
        {
            "topic": "Hypertension Guidelines",
            "content": "Blood pressure target for most adults is <130/80 mmHg. First-line treatments include ACE inhibitors, ARBs, calcium channel blockers, and thiazide diuretics."
        },
        {
            "topic": "Chest Pain Evaluation",
            "content": "Chest pain differential includes cardiac (MI, angina), pulmonary (PE, pneumonia), GI (GERD, esophageal spasm), and musculoskeletal causes. ECG and troponins are key initial tests."
        },
        {
            "topic": "Antibiotic Stewardship",
            "content": "Antibiotics should be prescribed only when bacterial infection is suspected. Narrow-spectrum agents are preferred. Duration should be as short as clinically appropriate."
        }
    ]
    
    def retrieve(self, query: str, top_k: int = 2) -> List[Dict]:
        """
        Simple keyword-based retrieval.
        In production: Use sentence transformers + vector DB.
        """
        query_terms = query.lower().split()
        scored_docs = []
        
        for doc in self.KNOWLEDGE_BASE:
            score = sum(1 for term in query_terms if term in doc["content"].lower() or term in doc["topic"].lower())
            if score > 0:
                scored_docs.append((score, doc))
        
        scored_docs.sort(key=lambda x: -x[0])
        return [doc for _, doc in scored_docs[:top_k]]
    
    def generate_context(self, query: str) -> str:
        """Generate context for RAG augmentation."""
        docs = self.retrieve(query)
        if not docs:
            return ""
        
        context = "Relevant Medical Information:\n"
        for doc in docs:
            context += f"- {doc['topic']}: {doc['content']}\n"
        return context
