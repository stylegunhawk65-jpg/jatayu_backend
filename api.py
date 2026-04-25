from fastapi import FastAPI
import joblib
import numpy as np
import uuid

app = FastAPI()

# LOAD MODEL
model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

# SESSION STORAGE
sessions = {}

# =========================
# NLP
# =========================
def extract(text):
    text = text.lower().replace(" ", "_")
    return [c for c in columns if c in text]

# =========================
# INIT STATE
# =========================
def init_state(symptoms):
    vec = np.zeros(len(columns))

    for s in symptoms:
        if s in columns:
            vec[columns.index(s)] = 1

    return {
        "vector": vec,
        "asked": [],
        "yes": set(symptoms),
        "no": set()
    }

# =========================
# PREDICT
# =========================
def predict(state):
    probs = model.predict_proba([state["vector"]])[0]
    classes = model.classes_

    pairs = list(zip(classes, probs))
    pairs.sort(key=lambda x: x[1], reverse=True)

    return [{"disease": d, "prob": float(p)} for d, p in pairs[:3]]

# =========================
# NEXT QUESTION
# =========================
def next_question(state):
    base_probs = model.predict_proba([state["vector"]])[0]

    best_symptom = None
    best_gain = 0

    for i, sym in enumerate(columns):
        if sym in state["yes"] or sym in state["no"]:
            continue

        temp_vec = state["vector"].copy()
        temp_vec[i] = 1

        new_probs = model.predict_proba([temp_vec])[0]
        gain = sum(abs(new_probs - base_probs))

        if gain > best_gain:
            best_gain = gain
            best_symptom = sym

    return best_symptom

# =========================
# ROUTES
# =========================

@app.get("/")
def home():
    return {"status": "running"}

@app.post("/start")
def start(symptoms: str):
    extracted = extract(symptoms)
    state = init_state(extracted)

    session_id = str(uuid.uuid4())
    sessions[session_id] = state

    q = next_question(state)

    return {
        "session_id": session_id,
        "prediction": predict(state),
        "question": q.replace("_", " ") if q else None
    }

@app.post("/answer")
def answer(session_id: str, answer: str):
    state = sessions.get(session_id)

    if not state:
        return {"error": "Invalid session"}

    last = state["asked"][-1] if state["asked"] else None

    if last:
        if answer == "yes":
            state["vector"][columns.index(last)] = 1
            state["yes"].add(last)
        else:
            state["no"].add(last)

    q = next_question(state)

    if q:
        state["asked"].append(q)

    return {
        "prediction": predict(state),
        "next_question": q.replace("_", " ") if q else None
    }

@app.post("/final")
def final(session_id: str):
    state = sessions.get(session_id)

    if not state:
        return {"error": "Invalid session"}

    return {
        "final_diagnosis": predict(state)
    }