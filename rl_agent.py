import json
import os
import random

ACTIONS = [
    ("Horror", "Short"), ("Horror", "Full"),
    ("Romance", "Short"), ("Romance", "Full"),
    ("Comedy", "Short"), ("Comedy", "Full"),
    ("Mystery", "Short"), ("Mystery", "Full"),
    ("Horror", "Tweet"), ("Romance", "Tweet"),
    ("Comedy", "Tweet"), ("Mystery", "Tweet"),
]

EMOTIONS = ["happy", "sad", "dark", "neutral", "excited", "calm"]

RL_DATA_FILE = "rl_data.json"

def load_q_table():
    if os.path.exists(RL_DATA_FILE):
        with open(RL_DATA_FILE, "r") as f:
            return json.load(f)
    q_table = {}
    for emotion in EMOTIONS:
        q_table[emotion] = {str(action): 0.0 for action in ACTIONS}
    return q_table

def save_q_table(q_table):
    with open(RL_DATA_FILE, "w") as f:
        json.dump(q_table, f, indent=2)

def suggest_action(emotion, epsilon=0.2):
    q_table = load_q_table()
    emotion = emotion.lower() if emotion.lower() in EMOTIONS else "neutral"
    if random.random() < epsilon:
        return random.choice(ACTIONS)
    scores = q_table.get(emotion, {})
    best = max(scores, key=scores.get)
    return eval(best)

def update_q_table(emotion, action, reward, alpha=0.1, gamma=0.9):
    q_table = load_q_table()
    emotion = emotion.lower() if emotion.lower() in EMOTIONS else "neutral"
    action_key = str(action)
    if emotion not in q_table:
        q_table[emotion] = {str(a): 0.0 for a in ACTIONS}
    current_q = q_table[emotion].get(action_key, 0.0)
    max_future_q = max(q_table[emotion].values())
    new_q = current_q + alpha * (reward + gamma * max_future_q - current_q)
    q_table[emotion][action_key] = round(new_q, 4)
    save_q_table(q_table)
    return new_q