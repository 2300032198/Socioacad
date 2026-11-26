import numpy as np
import pandas as pd
from typing import Dict, List

def generate_student_alert_summary(
    student_id: int,
    risk_probability: float,
    persona: str,
    top_risk_drivers: List[Dict],
    top_protective_factors: List[Dict],
    high_threshold: float = 0.70,
    medium_threshold: float = 0.45
) -> dict:
    """
    Generates a structured, human-readable early-warning alert with contextual intervention guidance.
    """
    if risk_probability >= high_threshold:
        alert_level = "CRITICAL / HIGH RISK"
        badge_color = "red"
        action_urgency = "Immediate advisor outreach required within 48 hours."
    elif risk_probability >= medium_threshold:
        alert_level = "MODERATE RISK"
        badge_color = "orange"
        action_urgency = "Schedule formative check-in and share study resources within 1 week."
    else:
        alert_level = "ON TRACK / SAFE"
        badge_color = "green"
        action_urgency = "Standard academic monitoring; positive reinforcement."

    # Build plain English explanation string
    driver_phrases = []
    for d in top_risk_drivers[:3]:
        feat = d["feature"]
        val = d["value"]
        
        if "spsvi" in feat.lower():
            driver_phrases.append(f"Elevated Socio-Psychological Vulnerability Index (SPSVI: {val:.2f})")
        elif "late_night" in feat.lower():
            driver_phrases.append(f"High late-night activity ratio ({val*100:.1f}%)")
        elif "sentiment_std" in feat.lower():
            driver_phrases.append(f"High emotional/sentiment volatility in communications (σ: {val:.2f})")
        elif "assessment" in feat.lower() or "score" in feat.lower():
            driver_phrases.append(f"Suboptimal assessment performance (avg score: {val:.1f})")
        elif "click" in feat.lower():
            driver_phrases.append(f"Depressed VLE LMS engagement volume ({val:.0f} clicks)")
        elif "centrality" in feat.lower() or "peer" in feat.lower():
            driver_phrases.append(f"Social isolation in peer interaction network (centrality: {val:.3f})")
        else:
            driver_phrases.append(f"{feat} (value: {val:.2f})")

    drivers_text = "; ".join(driver_phrases) if driver_phrases else "Multimodal digital disengagement pattern."
    
    # Persona-specific intervention strategies
    interventions = {
        "Consistent Engager": "Check for sudden acute life stress or burnout despite historically strong engagement.",
        "Crammer": "Provide time management coaching and scaffolded weekly micro-milestones to reduce deadline panic.",
        "Night Owl": "Discuss sleep hygiene and circadian disruption impact on academic focus; offer flexible afternoon office hours.",
        "Low Digital Footprint": "Encourage peer study group pairing and provide low-barrier forum engagement prompts to overcome isolation."
    }
    
    recommendation = interventions.get(persona, "Provide general tutoring support and check in on module pacing.")
    
    explanation_narrative = (
        f"Student #{student_id} classified as persona '{persona}' has been assigned a risk probability of "
        f"{risk_probability*100:.1f}% ({alert_level}). "
        f"Key risk triggers: {drivers_text}. "
        f"Recommended Action: {action_urgency} Strategy: {recommendation}"
    )
    
    return {
        "student_id": int(student_id),
        "risk_probability": round(float(risk_probability), 4),
        "alert_level": alert_level,
        "badge_color": badge_color,
        "persona": persona,
        "key_drivers_summary": drivers_text,
        "recommendation": recommendation,
        "action_urgency": action_urgency,
        "full_narrative": explanation_narrative
    }
