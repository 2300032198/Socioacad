import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def generate_report_figures():
    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    
    # 1. Ablation Comparison Plot
    ablation_df = pd.read_csv("reports/metrics/ablation_study.csv")
    plt.figure(figsize=(12, 6))
    
    x = np.arange(len(ablation_df))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, ablation_df["Macro_F1"], width, label="Macro-F1", color="#0284c7")
    bars2 = ax.bar(x + width/2, ablation_df["AUC_ROC"], width, label="AUC-ROC", color="#059669")
    
    ax.set_ylabel("Score (0.0 - 1.0)", fontsize=12)
    ax.set_title("SocioAcad-Net Model Benchmark & Ablation Study", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ablation_df["Model_Architecture"], rotation=25, ha="right", fontsize=10)
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig("reports/figures/ablation_comparison.png", dpi=300)
    plt.close()
    
    # 2. SPSVI Distribution by Persona
    master_df = pd.read_csv("data/processed/master_student_features.csv")
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=master_df, x="persona", y="spsvi_score", palette="Set2")
    plt.title("SPSVI Vulnerability Index Distribution Across Personas", fontsize=13, fontweight="bold")
    plt.xlabel("Digital Behaviour Persona Archetype", fontsize=11)
    plt.ylabel("SPSVI Score", fontsize=11)
    plt.tight_layout()
    plt.savefig("reports/figures/spsvi_by_persona.png", dpi=300)
    plt.close()
    
    # 3. Weekly Attention Heatmap
    attn_df = pd.read_csv("models/tea/tea_attention_weights.csv")
    attn_cols = [c for c in attn_df.columns if c.startswith("attn_week_")]
    avg_attn = attn_df[attn_cols].mean().values
    
    plt.figure(figsize=(10, 4))
    plt.plot(range(1, len(avg_attn) + 1), avg_attn, marker="o", color="#7c3aed", linewidth=2.5)
    plt.fill_between(range(1, len(avg_attn) + 1), avg_attn, alpha=0.2, color="#7c3aed")
    plt.title("Mean Temporal Attention Weights Across Academic Weeks (TEA Module)", fontsize=13, fontweight="bold")
    plt.xlabel("Academic Term Week (1 - 12)", fontsize=11)
    plt.ylabel("Normalized Attention Weight", fontsize=11)
    plt.xticks(range(1, len(avg_attn) + 1))
    plt.tight_layout()
    plt.savefig("reports/figures/tea_attention_weights.png", dpi=300)
    plt.close()
    print("Report figures successfully generated in reports/figures/")

if __name__ == "__main__":
    generate_report_figures()
