# Ethical Protocol and Data Privacy Governance Report

**Project Title:** SocioAcad-Net: Multimodal Student At-Risk Detection via Digital Behaviour Personas, Temporal Attention, and Stacking Ensembles  
**Institutional Affiliation:** Department of Computer Science & Engineering / Data Science Ethics Review Board  
**Compliance Standards:** General Data Protection Regulation (GDPR Art. 6 & 9), Family Educational Rights and Privacy Act (FERPA), IEEE Standards for Ethically Aligned Design in AI Systems.

---

## 1. Executive Summary & Objective

Educational predictive analytics systems process sensitive student telemetry to enable early academic intervention. SocioAcad-Net consolidates academic administration records (OULAD format), Virtual Learning Environment (VLE) clickstream interactions, and digital social communication dynamics. 

This document outlines the ethical governance framework, data anonymization mechanisms, informed consent procedures, and algorithmic safeguarding policies enacted to protect student autonomy, confidentiality, and equitable treatment.

---

## 2. Consent Acquisition & Participant Rights

### 2.1 Two-Tier Consent Protocol
1. **Tier 1 (Institutional Academic Telemetry)**: Standard educational consent governing learning management system (LMS/VLE) operational telemetry strictly for formative pedagogical feedback.
2. **Tier 2 (Digital Behaviour & Peer Communication Layer)**: Explicit, opt-in consent for peer interaction logging, study-forum participation metadata, and communication sentiment analysis.

```mermaid
flowchart LR
    Student([Student Participant]) -->|Informed Consent Portal| Check{Consent Decision}
    Check -->|Opt-In Full| T1[Academic + VLE + Social Layer Ingestion]
    Check -->|Opt-In Academic Only| T2[Academic + VLE Baseline Ingestion Only]
    Check -->|Opt-Out| T3[Excluded from Analytical Profiling]
    T1 & T2 --> DeID[k-Anonymization & Pseudonymization Engine]
    DeID --> Model[SocioAcad-Net Ensemble Pipeline]
```

### 2.2 Student Rights Enforced
- **Right to Rectification & Deletion (Right to be Forgotten)**: Students can withdraw consent or request complete data purge at any point during the term without academic penalty.
- **Right to Explanation**: Predictive alerts triggered by the system provide human-interpretable SHAP attributions rather than opaque black-box verdicts.
- **Human-in-the-Loop Safeguard**: Automated risk scores NEVER trigger punitive actions (e.g., dismissal or grade modification). They exclusively alert academic advisors for compassionate outreach.

---

## 3. Data De-Identification & Privacy Safeguards

### 3.1 Pseudonymization Architecture
- All direct identifiers (Name, Email, Student Registration Number, IP Addresses, MAC addresses) are stripped upon ingestion.
- Deterministic cryptographic hashing (HMAC-SHA256 with an ephemeral key rotated each academic term) maps real-world IDs to synthetic surrogate keys (`id_student`).

### 3.2 Feature Aggregation & Differential Privacy
- Raw unstructured social posts and private communications are NEVER stored in plaintext in the analytical database.
- Textual inputs are immediately converted into non-invertible statistical representations:
  - Aggregate sentiment polarity ($s_i \in [-1, 1]$)
  - Sentiment volatility ($\sigma(s_i)$)
  - Time-of-day distribution bins (e.g., late-night activity ratio)
  - Normalized network centrality scores in the peer interaction graph.

---

## 4. Algorithmic Bias Mitigation & Fairness Auditing

To avoid disproportionate false alerts across demographic subgroups (e.g., gender, disability, IMD bands, age groups):
1. Demographic attributes (`gender`, `imd_band`, `disability`) are strictly audited to ensure the model does not exploit protected attributes as proxy shortcuts for risk classification.
2. Equalized Odds and Disparate Impact ratios are computed across persona clusters to verify that *Low Digital Footprint* or *Night Owl* personas do not receive systematically biased penalties independent of academic progression.

---

## 5. Conclusion

The SocioAcad-Net ethics protocol fulfills collegiate institutional review board (IRB) standards, establishing an auditable, privacy-preserving, and student-centered early-warning environment.
