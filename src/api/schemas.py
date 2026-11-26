import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


def _check_finite_floats(model_obj: BaseModel):
    for name, val in model_obj.__dict__.items():
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"Field '{name}' must be a finite number (NaN/Inf/-Inf not allowed).")


class SocialPostItem(BaseModel):
    id_student: Optional[int] = None
    week: int = Field(..., ge=1, le=52)
    sentiment_polarity: float = Field(..., ge=-1.0, le=1.0)

    @model_validator(mode="after")
    def validate_finite(self):
        _check_finite_floats(self)
        return self


class WeeklyRecordItem(BaseModel):
    id_student: Optional[int] = None
    week: int = Field(..., ge=1, le=52)
    vle_clicks: float = Field(default=0.0, ge=0.0)
    spsvi_weekly: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_finite(self):
        _check_finite_floats(self)
        return self


class StudentFeaturePayload(BaseModel):
    id_student: Optional[int] = Field(default=0, description="Student surrogate identifier")
    code_module: str = Field(default="AAA")
    code_presentation: str = Field(default="2014J")
    gender: str = Field(default="M")
    highest_education: str = Field(default="A Level or Equivalent")
    imd_band: str = Field(default="50-60%")
    age_band: str = Field(default="0-35")
    num_of_prev_attempts: int = Field(default=0, ge=0)
    studied_credits: int = Field(default=60, gt=0)
    disability: str = Field(default="N")
    mean_assessment_score: float = Field(..., ge=0.0, le=100.0)
    min_assessment_score: float = Field(..., ge=0.0, le=100.0)
    avg_submission_date: float = Field(default=56.0, ge=0.0)
    total_vle_clicks: float = Field(..., ge=0.0)
    vle_click_std: float = Field(default=15.0, ge=0.0)
    total_late_night_clicks: float = Field(default=100.0, ge=0.0)
    vle_late_night_fraction: float = Field(default=0.2, ge=0.0, le=1.0)
    mean_sentiment: float = Field(default=0.1, ge=-1.0, le=1.0)
    sentiment_std: float = Field(default=0.5, ge=0.0)
    negative_post_ratio: float = Field(default=0.3, ge=0.0, le=1.0)
    positive_post_ratio: float = Field(default=0.6, ge=0.0, le=1.0)
    posting_frequency: float = Field(default=40.0, ge=0.0)
    late_night_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    avg_response_latency_hrs: float = Field(default=10.0, ge=0.0)
    engagement_diversity: float = Field(default=1.8, ge=0.0)
    degree_centrality: float = Field(default=0.005, ge=0.0)
    betweenness_centrality: float = Field(default=0.004, ge=0.0)
    pagerank: float = Field(default=0.001, ge=0.0)
    clustering_coefficient: float = Field(default=0.35, ge=0.0)
    spsvi_score: float = Field(..., ge=0.0, le=1.0)
    score_trend_slope: Optional[float] = None
    score_drop_w4_to_w12: Optional[float] = None
    score_volatility: Optional[float] = None
    early_assessment_score: Optional[float] = None
    vle_decay_ratio: Optional[float] = None
    vle_clicks_slope: Optional[float] = None
    vle_zero_activity_weeks: Optional[int] = None
    vle_cv: Optional[float] = None
    sentiment_trend_slope: Optional[float] = None
    late_term_spsvi_delta: Optional[float] = None
    neg_to_pos_post_ratio: Optional[float] = None
    clicks_per_credit: Optional[float] = None
    social_posts: Optional[List[SocialPostItem]] = Field(
        default=None, description="Optional raw weekly social post records used to compute sentiment_trend_slope"
    )
    weekly_records: Optional[List[WeeklyRecordItem]] = Field(
        default=None, description="Optional weekly sequence records used to compute late_term_spsvi_delta"
    )

    @model_validator(mode="after")
    def validate_finite_and_no_conflicts(self):
        _check_finite_floats(self)
        if self.social_posts and self.sentiment_trend_slope is not None:
            raise ValueError(
                "Conflicting inputs: provide either 'social_posts' OR precomputed 'sentiment_trend_slope', not both."
            )
        if self.weekly_records and self.late_term_spsvi_delta is not None:
            raise ValueError(
                "Conflicting inputs: provide either 'weekly_records' OR precomputed 'late_term_spsvi_delta', not both."
            )
        return self


class BatchPredictionRequest(BaseModel):
    students: List[StudentFeaturePayload] = Field(..., min_length=1, max_length=500)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    expires_in_seconds: int


class PredictionResponse(BaseModel):
    id_student: int
    risk_probability: float
    is_at_risk_predicted: int
    risk_tier: str
    threshold_used: float
    model_version: str
    advisory_only: bool = True
    alert_summary: Dict[str, Any]


class InterventionCreateRequest(BaseModel):
    id_student: int
    teacher_name: str
    intervention_note: str
    recommended_actions: str
    follow_up_date: str
    baseline_score: Optional[float] = None
    baseline_risk_prob: Optional[float] = None


class InterventionUpdateRequest(BaseModel):
    status: Optional[str] = None
    followup_score: Optional[float] = None
    followup_risk_prob: Optional[float] = None
    intervention_note: Optional[str] = None


class AlertStatusUpdateRequest(BaseModel):
    status: str
    acknowledged_by: Optional[str] = None
    resolution_note: Optional[str] = None


class NotificationPreferenceRequest(BaseModel):
    advisor_id: str = "default_advisor"
    email_enabled: bool = True
    min_severity: str = "HIGH"
    digest_frequency: str = "daily"
