import os
import json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path

def generate_or_load_social_layer(
    student_ids: list,
    latent_risks: list,
    synth_dir: str = "data/synthetic",
    num_weeks: int = 12,
    random_seed: int = 42
) -> dict:
    """
    Generates synthetic digital-behaviour layer and peer interaction graph:
    1. social_posts: student_id, week, timestamp, text, sentiment_polarity, post_type, hour_of_day, response_latency_hrs
    2. peer_network_graph: NetworkX graph of peer study/discussion interactions
    """
    np.random.seed(random_seed)
    synth_path = Path(synth_dir)
    synth_path.mkdir(parents=True, exist_ok=True)
    
    posts_file = synth_path / "student_social_posts.csv"
    graph_file = synth_path / "peer_interaction_graph.json"
    
    if posts_file.exists() and graph_file.exists():
        with open(graph_file, "r") as f:
            graph_data = json.load(f)
        G = nx.node_link_graph(graph_data)
        return {
            "social_posts": pd.read_csv(posts_file),
            "peer_graph": G
        }
        
    num_students = len(student_ids)
    
    # 1. Build Peer Study/Discussion Interaction Graph (Scale-Free Network using Barabási-Albert / Watts-Strogatz)
    G = nx.connected_watts_strogatz_graph(n=num_students, k=6, p=0.15, seed=random_seed)
    # Map graph nodes to student_ids
    mapping = {i: int(sid) for i, sid in enumerate(student_ids)}
    G = nx.relabel_nodes(G, mapping)
    
    # Calculate initial centrality metrics to modulate posting activity
    degrees = dict(G.degree())
    
    # Sample corpus of representative student posts
    positive_phrases = [
        "Finished the assignment early! Loved this module topic.",
        "Great lecture today on optimization and gradients.",
        "Collaborated with peers in the study room, feeling confident.",
        "The project rubric is super clear, aiming for a distinction.",
        "Super helpful feedback from the tutor on quiz 1!"
    ]
    neutral_phrases = [
        "Does anyone know when the deadline for task 2 is?",
        "Posting the notes for chapter 4 discussion group.",
        "Looking for a study group member for the weekly lab.",
        "Can someone confirm if the lecture recording is uploaded?",
        "Submitting the code snippet for peer review."
    ]
    negative_phrases = [
        "I am completely overwhelmed by this week's coursework.",
        "Struggling to keep up with the deadlines, feeling burnt out.",
        "Failed the practice test and don't understand the concepts at all.",
        "I haven't slept in 48 hours trying to finish this backlog.",
        "Thinking about dropping this module, nothing makes sense."
    ]
    
    post_records = []
    
    for sid, risk in zip(student_ids, latent_risks):
        deg = degrees.get(sid, 3)
        # Average posts per week depends on engagement and degree
        base_posts_per_week = max(0.5, (deg / 2.0) + (1.0 - risk) * 3.0)
        
        for w in range(1, num_weeks + 1):
            # If high risk, posting frequency may drop or show panic bursts near deadlines
            if risk > 0.5:
                # Disengaged or frantic cramming
                weekly_post_count = np.random.poisson(max(0.2, base_posts_per_week * (0.6 if w < 8 else 0.3)))
            else:
                weekly_post_count = np.random.poisson(base_posts_per_week)
                
            for p_idx in range(weekly_post_count):
                # High risk students post significantly more late at night (23:00 - 05:00)
                if np.random.rand() < (0.15 + 0.55 * risk):
                    hour = np.random.choice([23, 0, 1, 2, 3, 4])
                else:
                    hour = np.random.choice(range(8, 22))
                    
                # High risk correlates with negative sentiment & high sentiment volatility
                sentiment_prob = [
                    np.clip(0.1 + 0.65 * risk, 0.05, 0.85), # Negative
                    0.25,                                   # Neutral
                    np.clip(0.65 - 0.55 * risk, 0.05, 0.85) # Positive
                ]
                sentiment_prob = np.array(sentiment_prob) / sum(sentiment_prob)
                sentiment_category = np.random.choice(["neg", "neu", "pos"], p=sentiment_prob)
                
                if sentiment_category == "pos":
                    text = np.random.choice(positive_phrases)
                    polarity = np.random.uniform(0.4, 0.95)
                    post_type = np.random.choice(["discussion", "resource", "question"], p=[0.5, 0.3, 0.2])
                elif sentiment_category == "neu":
                    text = np.random.choice(neutral_phrases)
                    polarity = np.random.uniform(-0.1, 0.2)
                    post_type = np.random.choice(["question", "discussion"], p=[0.6, 0.4])
                else:
                    text = np.random.choice(negative_phrases)
                    polarity = np.random.uniform(-0.95, -0.3)
                    post_type = np.random.choice(["venting", "question"], p=[0.7, 0.3])
                    
                # Response latency in hours (high risk students take longer to respond)
                latency = np.clip(np.random.exponential(scale=4.0 + 20.0 * risk), 0.2, 72.0)
                
                post_records.append({
                    "id_student": sid,
                    "week": w,
                    "hour_of_day": int(hour),
                    "is_late_night": 1 if (hour >= 23 or hour <= 5) else 0,
                    "text": text,
                    "sentiment_polarity": round(polarity, 3),
                    "post_type": post_type,
                    "response_latency_hrs": round(latency, 2)
                })
                
    posts_df = pd.DataFrame(post_records)
    posts_df.to_csv(posts_file, index=False)
    
    # Save network graph
    graph_data = nx.node_link_data(G)
    with open(graph_file, "w") as f:
        json.dump(graph_data, f)
        
    return {
        "social_posts": posts_df,
        "peer_graph": G
    }
