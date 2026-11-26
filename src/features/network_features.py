import networkx as nx
import pandas as pd
import numpy as np

def extract_networkx_features(G: nx.Graph, student_ids: list = None) -> pd.DataFrame:
    """
    Extracts social network centrality and topology metrics for each student:
    - degree_centrality
    - betweenness_centrality
    - pagerank
    - clustering_coefficient
    - peer_connection_count
    """
    if student_ids is None:
        student_ids = list(G.nodes())
        
    deg_centrality = nx.degree_centrality(G)
    between_centrality = nx.betweenness_centrality(G)
    pagerank_scores = nx.pagerank(G)
    clustering_coeffs = nx.clustering(G)
    
    records = []
    for sid in student_ids:
        records.append({
            "id_student": sid,
            "degree_centrality": round(float(deg_centrality.get(sid, 0.0)), 5),
            "betweenness_centrality": round(float(between_centrality.get(sid, 0.0)), 5),
            "pagerank": round(float(pagerank_scores.get(sid, 0.0)), 5),
            "clustering_coefficient": round(float(clustering_coeffs.get(sid, 0.0)), 5),
            "peer_connection_count": int(G.degree(sid)) if sid in G else 0
        })
        
    return pd.DataFrame(records)
