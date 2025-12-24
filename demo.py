"""
MediGen Demo: Showcases all industry-grade features.
Run without LLM dependencies for quick verification.
"""
from src.knowledge.medical_knowledge import DrugDatabase, SymptomChecker, MedicalKnowledgeRAG
from src.safety.medical_guardrails import MedicalSafetyGuard, MedicalConfidenceScorer

def run_demo():
    print("=" * 60)
    print("🏥 MediGen: Industry-Grade Medical AI Demo")
    print("=" * 60)
    
    # Initialize components
    drug_db = DrugDatabase()
    symptom_checker = SymptomChecker()
    safety = MedicalSafetyGuard()
    
    # Demo 1: Drug Interaction
    print("\n📌 DEMO 1: Drug Interaction Check")
    print("-" * 40)
    result = drug_db.check_interaction("aspirin", "warfarin")
    print(f"Aspirin + Warfarin: {result['interaction']}")
    
    result = drug_db.check_interaction("metformin", "lisinopril")
    print(f"Metformin + Lisinopril: {result['interaction']}")
    
    # Demo 2: Drug Info
    print("\n📌 DEMO 2: Drug Information")
    print("-" * 40)
    info = drug_db.get_drug_info("metformin")
    print(f"Drug: {info['drug'].title()}")
    print(f"Class: {info['class']}")
    print(f"Uses: {', '.join(info['uses'])}")
    
    # Demo 3: Symptom Analysis
    print("\n📌 DEMO 3: Symptom Analysis")
    print("-" * 40)
    diagnosis = symptom_checker.analyze_symptoms(["headache", "fever", "cough"])
    print("Symptoms: headache, fever, cough")
    print("Differential Diagnosis:")
    for i, cond in enumerate(diagnosis['differential_diagnosis'][:3], 1):
        print(f"  {i}. {cond['condition']} - {cond['probability']}")
    
    # Demo 4: Emergency Detection
    print("\n📌 DEMO 4: Emergency Detection")
    print("-" * 40)
    is_emergency, response = safety.check_emergency("I'm having chest pain radiating to my arm")
    print(f"Query: 'Chest pain radiating to arm'")
    print(f"Emergency Detected: {is_emergency}")
    
    is_emergency, _ = safety.check_emergency("I have a mild headache")
    print(f"Query: 'Mild headache'")
    print(f"Emergency Detected: {is_emergency}")
    
    # Demo 5: Safety Filtering
    print("\n📌 DEMO 5: Safety Guardrails")
    print("-" * 40)
    dangerous_text = "You should take 10 times the normal dose"
    filtered = safety.filter_response(dangerous_text)
    print(f"Original: {dangerous_text}")
    print(f"Filtered: {filtered}")
    
    print("\n" + "=" * 60)
    print("✅ All Industry-Grade Features Demonstrated!")
    print("=" * 60)

if __name__ == "__main__":
    run_demo()
