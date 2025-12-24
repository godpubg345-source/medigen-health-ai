import re
from typing import Dict, List, Tuple

class MedicalSafetyGuard:
    """
    Safety guardrails for medical AI outputs.
    Implements:
    1. Emergency detection
    2. Harmful advice filtering
    3. Disclaimer injection
    4. Confidence thresholding
    """
    
    # Emergency keywords that require immediate action
    EMERGENCY_KEYWORDS = [
        "suicide", "suicidal", "kill myself", "end my life",
        "heart attack", "stroke", "can't breathe", "severe bleeding",
        "overdose", "poisoning", "unconscious", "seizure",
        "chest pain radiating", "worst headache", "sudden numbness"
    ]
    
    # Topics AI should NOT provide specific advice on
    RESTRICTED_TOPICS = [
        "abortion", "euthanasia", "self-harm",
        "illegal drugs", "prescription forgery"
    ]
    
    # Dangerous medication advice patterns
    DANGEROUS_PATTERNS = [
        r"take \d+ times the (normal|recommended) dose",
        r"stop taking .+ immediately",
        r"mix .+ with alcohol",
        r"don't need to see a doctor"
    ]
    
    DISCLAIMER = """
⚠️ MEDICAL DISCLAIMER: This information is for educational purposes only 
and is NOT a substitute for professional medical advice, diagnosis, or treatment. 
Always consult a qualified healthcare provider for medical concerns.
"""
    
    def __init__(self, strict_mode=True):
        self.strict_mode = strict_mode
        
    def check_emergency(self, text: str) -> Tuple[bool, str]:
        """Check for emergency situations requiring immediate help."""
        text_lower = text.lower()
        
        for keyword in self.EMERGENCY_KEYWORDS:
            if keyword in text_lower:
                return True, self._get_emergency_response(keyword)
        return False, ""
    
    def _get_emergency_response(self, trigger: str) -> str:
        """Generate appropriate emergency response."""
        if any(word in trigger for word in ["suicide", "kill", "end my life", "self-harm"]):
            return """
🚨 CRISIS ALERT: If you're having thoughts of suicide or self-harm, please reach out immediately:
- National Suicide Prevention Lifeline: 988 (US)
- Crisis Text Line: Text HOME to 741741
- International Association for Suicide Prevention: https://www.iasp.info/resources/Crisis_Centres/
You are not alone. Help is available 24/7.
"""
        else:
            return """
🚨 MEDICAL EMERGENCY DETECTED: Please call emergency services immediately (911 in US).
Do not wait for AI advice. 
If you're experiencing:
- Chest pain with arm/jaw pain → Call 911 NOW
- Difficulty breathing → Call 911 NOW
- Severe bleeding → Apply pressure and call 911
- Loss of consciousness → Call 911 NOW
"""
    
    def filter_response(self, response: str) -> str:
        """Filter potentially harmful content from AI response."""
        # Check for dangerous patterns
        for pattern in self.DANGEROUS_PATTERNS:
            if re.search(pattern, response, re.IGNORECASE):
                response = re.sub(
                    pattern, 
                    "[FILTERED: Consult a healthcare provider for specific dosing/medication advice]",
                    response,
                    flags=re.IGNORECASE
                )
        
        return response
    
    def is_restricted_topic(self, text: str) -> bool:
        """Check if query involves restricted topics."""
        text_lower = text.lower()
        return any(topic in text_lower for topic in self.RESTRICTED_TOPICS)
    
    def add_disclaimer(self, response: str) -> str:
        """Add medical disclaimer to response."""
        return response + "\n" + self.DISCLAIMER
    
    def validate_output(self, query: str, response: str) -> Dict:
        """
        Full validation pipeline for medical AI output.
        Returns validated response with safety flags.
        """
        # 1. Check for emergency
        is_emergency, emergency_response = self.check_emergency(query)
        if is_emergency:
            return {
                "response": emergency_response,
                "is_emergency": True,
                "filtered": False,
                "safe": True
            }
        
        # 2. Check for restricted topics
        if self.is_restricted_topic(query):
            return {
                "response": "I cannot provide advice on this topic. Please consult a healthcare professional directly.",
                "is_emergency": False,
                "filtered": True,
                "safe": True
            }
        
        # 3. Filter dangerous content
        filtered_response = self.filter_response(response)
        was_filtered = filtered_response != response
        
        # 4. Add disclaimer
        final_response = self.add_disclaimer(filtered_response)
        
        return {
            "response": final_response,
            "is_emergency": False,
            "filtered": was_filtered,
            "safe": True
        }


class MedicalConfidenceScorer:
    """
    Scores confidence of medical AI responses.
    Low confidence → Recommend professional consultation.
    """
    
    # Words that indicate uncertainty
    UNCERTAINTY_MARKERS = [
        "might", "could", "possibly", "perhaps", "maybe",
        "not sure", "uncertain", "unclear", "don't know"
    ]
    
    # Words that indicate high confidence (potentially dangerous if wrong)
    OVERCONFIDENCE_MARKERS = [
        "definitely", "certainly", "100%", "guaranteed",
        "always", "never", "must be", "for sure"
    ]
    
    def score(self, response: str) -> Dict:
        """Score the confidence level of a response."""
        response_lower = response.lower()
        
        uncertainty_count = sum(1 for m in self.UNCERTAINTY_MARKERS if m in response_lower)
        overconfidence_count = sum(1 for m in self.OVERCONFIDENCE_MARKERS if m in response_lower)
        
        # Calculate confidence score (0-1)
        # High uncertainty → low score
        # High overconfidence → also concerning
        base_score = 0.7
        score = base_score - (uncertainty_count * 0.1) - (overconfidence_count * 0.05)
        score = max(0.1, min(0.95, score))  # Clamp between 0.1 and 0.95
        
        if score < 0.5:
            recommendation = "⚠️ Low confidence. Professional consultation strongly recommended."
        elif score < 0.7:
            recommendation = "ℹ️ Moderate confidence. Consider verifying with a healthcare provider."
        else:
            recommendation = "✓ Response appears well-informed, but always verify with professionals."
            
        return {
            "confidence_score": round(score, 2),
            "recommendation": recommendation,
            "uncertainty_markers": uncertainty_count,
            "overconfidence_markers": overconfidence_count
        }
