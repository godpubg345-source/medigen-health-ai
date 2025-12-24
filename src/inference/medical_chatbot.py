import sys
from typing import Optional

class MediGenChatbot:
    """
    Full-featured Medical AI Assistant.
    Combines: LLM + RAG + Drug DB + Symptom Checker + Safety Layer
    """
    
    def __init__(self, use_llm=False):
        # Initialize components
        from ..knowledge.medical_knowledge import DrugDatabase, SymptomChecker, MedicalKnowledgeRAG
        from ..safety.medical_guardrails import MedicalSafetyGuard, MedicalConfidenceScorer
        
        self.drug_db = DrugDatabase()
        self.symptom_checker = SymptomChecker()
        self.knowledge_rag = MedicalKnowledgeRAG()
        self.safety_guard = MedicalSafetyGuard()
        self.confidence_scorer = MedicalConfidenceScorer()
        
        self.use_llm = use_llm
        self.llm = None
        
        if use_llm:
            from ..models.medical_llm import MedicalLLM
            self.llm = MedicalLLM(model_name="tinyllama", load_in_4bit=True)
            self.llm.load_base_model()
    
    def _detect_intent(self, query: str) -> str:
        """Detect the type of medical query."""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ["interact", "take with", "mix", "combine"]):
            return "drug_interaction"
        elif any(word in query_lower for word in ["symptom", "feeling", "experiencing", "pain", "ache"]):
            return "symptom_check"
        elif any(word in query_lower for word in ["what is", "tell me about", "information", "side effect"]):
            return "drug_info"
        else:
            return "general_medical"
    
    def _parse_drugs(self, query: str) -> list:
        """Extract drug names from query."""
        known_drugs = list(self.drug_db.DRUGS.keys())
        found = [drug for drug in known_drugs if drug in query.lower()]
        return found
    
    def _parse_symptoms(self, query: str) -> list:
        """Extract symptoms from query."""
        known_symptoms = list(self.symptom_checker.SYMPTOM_DISEASE_MAP.keys())
        query_lower = query.lower().replace("_", " ")
        found = [s for s in known_symptoms if s.replace("_", " ") in query_lower]
        return found
    
    def process_query(self, query: str) -> dict:
        """Process a medical query with full pipeline."""
        
        # 1. Safety check (emergency detection)
        is_emergency, emergency_resp = self.safety_guard.check_emergency(query)
        if is_emergency:
            return {"response": emergency_resp, "type": "emergency", "safe": True}
        
        # 2. Detect intent
        intent = self._detect_intent(query)
        
        # 3. Process based on intent
        if intent == "drug_interaction":
            drugs = self._parse_drugs(query)
            if len(drugs) >= 2:
                interaction = self.drug_db.check_interaction(drugs[0], drugs[1])
                response = self._format_interaction(interaction)
            elif len(drugs) == 1:
                info = self.drug_db.get_drug_info(drugs[0])
                response = self._format_drug_info(info)
            else:
                response = "Please specify the drug names you want to check."
            return {"response": response, "type": intent, "safe": True}
            
        elif intent == "symptom_check":
            symptoms = self._parse_symptoms(query)
            if symptoms:
                diagnosis = self.symptom_checker.analyze_symptoms(symptoms)
                response = self._format_diagnosis(diagnosis)
            else:
                response = "Please describe your symptoms more specifically (e.g., headache, fever, cough)."
            return {"response": response, "type": intent, "safe": True}
            
        elif intent == "drug_info":
            drugs = self._parse_drugs(query)
            if drugs:
                info = self.drug_db.get_drug_info(drugs[0])
                response = self._format_drug_info(info)
            else:
                response = "Please specify which medication you'd like information about."
            return {"response": response, "type": intent, "safe": True}
            
        else:  # general_medical
            # Use RAG + LLM if available
            context = self.knowledge_rag.generate_context(query)
            
            if self.use_llm and self.llm:
                prompt = f"Medical context:\n{context}\n\nPatient question: {query}\n\nDoctor response:"
                response = self.llm.generate(prompt)
            else:
                if context:
                    response = f"Based on medical knowledge:\n{context}"
                else:
                    response = "I don't have specific information on that topic. Please consult a healthcare provider."
            
            # Validate and score
            validated = self.safety_guard.validate_output(query, response)
            confidence = self.confidence_scorer.score(response)
            
            return {
                "response": validated["response"],
                "type": intent,
                "confidence": confidence,
                "safe": validated["safe"]
            }
    
    def _format_interaction(self, interaction: dict) -> str:
        """Format drug interaction result."""
        if interaction.get("found"):
            return f"""
💊 Drug Interaction Check: {interaction['drug1'].title()} + {interaction['drug2'].title()}

⚠️ {interaction['interaction']}

Recommendation: Consult your pharmacist or doctor before combining these medications.
"""
        else:
            return f"""
💊 Drug Interaction Check: {interaction['drug1'].title()} + {interaction['drug2'].title()}

✅ No known interaction in our database.

Note: This doesn't mean no interaction exists. Always verify with a healthcare professional.
"""
    
    def _format_drug_info(self, info: dict) -> str:
        """Format drug information."""
        if "error" in info:
            return info["error"]
        
        return f"""
💊 {info['drug'].title()} ({info['class']})

📋 Uses: {', '.join(info['uses'])}

⚠️ Side Effects: {', '.join(info['side_effects'])}

🚫 Contraindications: {', '.join(info['contraindications'])}

💡 Note: This is general information. Consult your doctor for personalized advice.
"""
    
    def _format_diagnosis(self, diagnosis: dict) -> str:
        """Format symptom check result."""
        if "error" in diagnosis:
            return diagnosis["error"]
        
        output = f"""
🩺 Symptom Analysis for: {', '.join(diagnosis['symptoms'])}

📊 Possible Conditions:
"""
        for i, cond in enumerate(diagnosis['differential_diagnosis'], 1):
            urgent_flag = "🔴" if cond['urgent'] else "🟢"
            output += f"  {i}. {cond['condition']} - {cond['probability']} {urgent_flag}\n"
            output += f"     Specialist: {cond['specialist']}\n"
        
        if diagnosis['urgent_care_needed']:
            output += "\n⚠️ URGENT: Some conditions require immediate medical attention!\n"
        
        output += f"\n{diagnosis['disclaimer']}"
        return output


def run_interactive():
    """Run interactive chatbot session."""
    print("=" * 60)
    print("🏥 MediGen: Your AI Medical Assistant")
    print("=" * 60)
    print("Type 'quit' to exit. Type 'help' for usage examples.\n")
    
    chatbot = MediGenChatbot(use_llm=False)  # Set True if you have GPU
    
    while True:
        try:
            query = input("You: ").strip()
            if query.lower() == 'quit':
                print("Goodbye! Stay healthy! 🏥")
                break
            elif query.lower() == 'help':
                print("""
Examples:
- "Can I take aspirin with warfarin?"
- "What is metformin used for?"
- "I have headache and fever"
- "Tell me about diabetes management"
""")
                continue
            elif not query:
                continue
                
            result = chatbot.process_query(query)
            print(f"\nMediGen: {result['response']}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

if __name__ == "__main__":
    run_interactive()
