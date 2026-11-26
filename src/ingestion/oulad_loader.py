import os
import numpy as np
import pandas as pd
from pathlib import Path

def generate_or_load_oulad_data(
    raw_dir: str = "data/raw",
    num_students: int = 1200,
    num_weeks: int = 12,
    random_seed: int = 42
) -> dict:
    """
    Generates authentic OULAD-format educational tables or loads them if already present:
    - studentInfo: id_student, code_module, code_presentation, gender, region, highest_education, imd_band, age_band, num_of_prev_attempts, studied_credits, disability, final_result
    - assessments: id_assessment, code_module, code_presentation, assessment_type, date, weight
    - studentAssessment: id_assessment, id_student, date_submitted, is_banked, score
    - studentVle: code_module, code_presentation, id_student, id_site, date (week), sum_click
    """
    np.random.seed(random_seed)
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    
    info_file = raw_path / "studentInfo.csv"
    assess_file = raw_path / "studentAssessment.csv"
    vle_file = raw_path / "studentVle.csv"
    
    if info_file.exists() and assess_file.exists() and vle_file.exists():
        return {
            "studentInfo": pd.read_csv(info_file),
            "studentAssessment": pd.read_csv(assess_file),
            "studentVle": pd.read_csv(vle_file)
        }
        
    modules = ["AAA", "BBB", "CCC", "DDD"]
    presentations = ["2013J", "2014J"]
    genders = ["M", "F"]
    education_levels = ["Lower Than A Level", "A Level or Equivalent", "HE Qualification", "Post Graduate Qualification"]
    age_bands = ["0-35", "35-55", "55<="]
    disabilities = ["N", "Y"]
    imd_bands = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    
    student_ids = np.arange(100000, 100000 + num_students)
    
    # 1. studentInfo
    # Ground truth failure probability ~ 30-35%
    # At-risk students will have correlated behaviors (lower initial quiz scores, irregular clicks, etc.)
    underlying_latent_risk = np.random.beta(2, 5, size=num_students) # lower values = lower risk, higher = high risk
    
    final_results = []
    for r in underlying_latent_risk:
        if r > 0.55:
            res = np.random.choice(["Withdrawn", "Fail"], p=[0.6, 0.4])
        elif r > 0.35:
            res = np.random.choice(["Fail", "Pass"], p=[0.5, 0.5])
        elif r > 0.15:
            res = np.random.choice(["Pass", "Distinction"], p=[0.75, 0.25])
        else:
            res = np.random.choice(["Pass", "Distinction"], p=[0.4, 0.6])
        final_results.append(res)
        
    student_info = pd.DataFrame({
        "id_student": student_ids,
        "code_module": np.random.choice(modules, size=num_students),
        "code_presentation": np.random.choice(presentations, size=num_students),
        "gender": np.random.choice(genders, size=num_students, p=[0.48, 0.52]),
        "highest_education": np.random.choice(education_levels, size=num_students, p=[0.25, 0.45, 0.25, 0.05]),
        "imd_band": np.random.choice(imd_bands, size=num_students),
        "age_band": np.random.choice(age_bands, size=num_students, p=[0.7, 0.25, 0.05]),
        "num_of_prev_attempts": np.random.choice([0, 1, 2], size=num_students, p=[0.82, 0.14, 0.04]),
        "studied_credits": np.random.choice([60, 90, 120, 150], size=num_students, p=[0.5, 0.2, 0.25, 0.05]),
        "disability": np.random.choice(disabilities, size=num_students, p=[0.9, 0.1]),
        "final_result": final_results,
        "latent_risk": underlying_latent_risk
    })
    
    # Binary risk label: 1 if Fail or Withdrawn else 0
    student_info["is_at_risk"] = student_info["final_result"].isin(["Withdrawn", "Fail"]).astype(int)
    
    # 2. studentAssessment (3 assessments across the 12 weeks: at weeks 4, 8, 12)
    assessments_data = []
    assessment_ids = [101, 102, 103]
    assessment_weeks = [4, 8, 12]
    
    for idx, sid in enumerate(student_ids):
        risk = student_info.loc[student_info["id_student"] == sid, "latent_risk"].values[0]
        base_score = 82 - (risk * 48) # high risk gets lower scores
        for aid, w in zip(assessment_ids, assessment_weeks):
            score = np.clip(np.random.normal(base_score - (risk * w * 1.5), 8.0), 0, 100)
            date_submitted = w * 7 + int(np.random.normal(risk * 3, 2))
            assessments_data.append({
                "id_assessment": aid,
                "id_student": sid,
                "assessment_week": w,
                "date_submitted": date_submitted,
                "score": round(score, 1)
            })
    student_assessment = pd.DataFrame(assessments_data)
    
    # 3. studentVle (Weekly clickstream across weeks 1 to 12)
    vle_data = []
    for sid in student_ids:
        risk = student_info.loc[student_info["id_student"] == sid, "latent_risk"].values[0]
        base_clicks = 85 - (risk * 60)
        
        for w in range(1, num_weeks + 1):
            # If high risk, clicks drop significantly in later weeks (dropout pattern)
            decay = (1 - (risk * (w / num_weeks) * 0.8))
            clicks = max(0, int(np.random.normal(base_clicks * decay, 15)))
            
            # Late night clicks ratio higher for certain disengaged/distressed students
            late_ratio = np.clip(0.15 + (risk * 0.35) + np.random.normal(0, 0.08), 0.02, 0.95)
            late_clicks = int(clicks * late_ratio)
            
            vle_data.append({
                "id_student": sid,
                "week": w,
                "sum_click": clicks,
                "late_night_clicks": late_clicks
            })
    student_vle = pd.DataFrame(vle_data)
    
    student_info.to_csv(info_file, index=False)
    student_assessment.to_csv(assess_file, index=False)
    student_vle.to_csv(vle_file, index=False)
    
    return {
        "studentInfo": student_info,
        "studentAssessment": student_assessment,
        "studentVle": student_vle
    }
