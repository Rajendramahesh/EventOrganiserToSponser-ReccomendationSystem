from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import io
from fastapi.responses import StreamingResponse, FileResponse
import os

# ── Encoding maps (exact from notebook) ───────────────────────────────────
ATTENDEE_MAP = {"< 100": 50, "100 - 500": 300, "500 - 1000": 750, "> 1000": 1500}
FREQ_MAP     = {"Weekly": 52, "Monthly": 12, "Quarterly": 4, "Quaterly": 4, "Annually": 1}
W_TEXT, W_AUDIENCE, W_FREQ = 0.60, 0.25, 0.15

# ── GitHub URLs ────────────────────────────────────────────────────────────
ORG_URL = "https://raw.githubusercontent.com/job-com-692/testdata/refs/heads/main/Event_Organisers_50.csv"
SPO_URL = "https://raw.githubusercontent.com/job-com-692/testdata/refs/heads/main/Sponsors_50.csv"

# ── Global state ───────────────────────────────────────────────────────────
state = {
    "model": None,
    "index": None,
    "org_df": None,
    "spo_df": None,
    "org_vectors": None,
    "ready": False,
}


def clean_text(s):
    return s.fillna("").str.lower().str.strip()


def normalize(series, mn, mx):
    return (series - mn) / (mx - mn)


def build_final_vectors(embeddings, df):
    text_part     = embeddings * W_TEXT
    audience_part = df["attendee_norm"].values.reshape(-1, 1) * W_AUDIENCE
    freq_part     = df["freq_norm"].values.reshape(-1, 1) * W_FREQ
    return np.hstack([text_part, audience_part, freq_part]).astype("float32")


def load_and_build():
    """Exact pipeline from notebook — no logic changes."""
    org = pd.read_csv(ORG_URL)
    spo = pd.read_csv(SPO_URL)

    org.columns = org.columns.str.strip()
    spo.columns = spo.columns.str.strip()

    org = org.dropna(subset=["Vision", "Industry_targeted"], how="all").drop_duplicates()
    org["Vision"]             = clean_text(org["Vision"])
    org["Industry_targeted"] = clean_text(org["Industry_targeted"])
    org["Events_freq"]        = org["Events_freq"].str.strip()
    org["Avg_attendees"]      = org["Avg_attendees"].str.strip()

    spo = spo.dropna(subset=["About", "Industry"], how="all").drop_duplicates()
    spo["About"]              = clean_text(spo["About"])
    spo["Industry"]           = clean_text(spo["Industry"])
    spo["Pref_event_freq"]    = spo["Pref_event_freq"].str.strip()
    spo["pref_avg_attendees"] = spo["pref_avg_attendees"].str.strip()

    org["org_text"]     = org["Vision"] + " " + org["Industry_targeted"]
    spo["sponsor_text"] = spo["About"]  + " " + spo["Industry"]

    org["attendee_num"] = org["Avg_attendees"].map(ATTENDEE_MAP)
    org["freq_num"]     = org["Events_freq"].map(FREQ_MAP)
    spo["attendee_num"] = spo["pref_avg_attendees"].map(ATTENDEE_MAP)
    spo["freq_num"]     = spo["Pref_event_freq"].map(FREQ_MAP)

    all_att = pd.concat([org["attendee_num"], spo["attendee_num"]])
    all_frq = pd.concat([org["freq_num"],     spo["freq_num"]])
    att_min, att_max = all_att.min(), all_att.max()
    frq_min, frq_max = all_frq.min(), all_frq.max()

    org["attendee_norm"] = normalize(org["attendee_num"], att_min, att_max)
    org["freq_norm"]     = normalize(org["freq_num"],     frq_min, frq_max)
    spo["attendee_norm"] = normalize(spo["attendee_num"], att_min, att_max)
    spo["freq_norm"]     = normalize(spo["freq_num"],     frq_min, frq_max)

    model   = state["model"]
    org_emb = model.encode(org["org_text"].tolist())
    spo_emb = model.encode(spo["sponsor_text"].tolist())

    org_vecs = build_final_vectors(org_emb, org)
    spo_vecs = build_final_vectors(spo_emb, spo)

    faiss.normalize_L2(org_vecs)
    faiss.normalize_L2(spo_vecs)

    d     = spo_vecs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(spo_vecs)

    state.update({"index": index, "org_df": org, "spo_df": spo,
                  "org_vectors": org_vecs, "ready": True})


# ── Lifespan ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading SBERT model...")
    state["model"] = SentenceTransformer("all-MiniLM-L6-v2")
    print("Building index from GitHub data...")
    load_and_build()
    print("Ready!")
    yield


app = FastAPI(title="Sponsor Recommendation API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"))


@app.get("/health")
def health():
    return {"ready": state["ready"]}


@app.post("/refresh")
def refresh():
    try:
        load_and_build()
        return {"status": "ok", "organizers": len(state["org_df"]), "sponsors": len(state["spo_df"])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/data")
def get_data():
    if not state["ready"]:
        raise HTTPException(status_code=503, detail="Not ready")
    org = state["org_df"]
    spo = state["spo_df"]
    return {
        "organizers": org[["Name", "Vision", "Industry_targeted", "Avg_attendees",
                            "Events_freq", "Digital_reach_range", "Event_type"]].to_dict(orient="records"),
        "sponsors":   spo[["Name", "About", "Industry", "Pref_event_freq", "pref_avg_attendees"]].to_dict(orient="records"),
    }


def _get_recs(org_idx, top_n):
    org     = state["org_df"]
    spo     = state["spo_df"]
    index   = state["index"]
    org_vec = state["org_vectors"][org_idx].reshape(1, -1)
    top_n   = min(top_n, len(spo))

    scores, indices = index.search(org_vec, top_n)
    results = []
    org_row = org.iloc[org_idx]

    for rank, (spo_idx, score) in enumerate(zip(indices[0], scores[0]), 1):
        spo_row = spo.iloc[spo_idx]
        reasons = []
        if org_row["Industry_targeted"] in spo_row["sponsor_text"]:
            reasons.append(f"Industry match ({org_row['Industry_targeted']})")
        if org_row["Avg_attendees"] == spo_row["pref_avg_attendees"]:
            reasons.append("Audience size fit")
        if org_row["Events_freq"].lower() == spo_row["Pref_event_freq"].lower():
            reasons.append("Frequency match")
        if not reasons:
            reasons.append("Semantic similarity")

        results.append({
            "rank":             rank,
            "sponsor_name":     spo_row["Name"],
            "sponsor_Industry": spo_row["Industry"],
            "sponsor_about":    spo_row["About"],
            "score":            round(float(score), 4),
            "why":              " | ".join(reasons),
        })
    return results


@app.get("/recommend")
def recommend(organizer: str, top_n: int = 3):
    if not state["ready"]:
        raise HTTPException(status_code=503, detail="Not ready")
    org     = state["org_df"]
    matches = org[org["Name"].str.strip() == organizer.strip()]
    if matches.empty:
        raise HTTPException(status_code=404, detail="Organizer not found")
    iloc_idx = org.index.get_loc(matches.index[0])
    return {"organizer": organizer, "recommendations": _get_recs(iloc_idx, top_n)}


@app.get("/recommend/all")
def recommend_all(top_n: int = 5):
    if not state["ready"]:
        raise HTTPException(status_code=503, detail="Not ready")
    org = state["org_df"]
    return [{"organizer": org.iloc[i]["Name"], "recommendations": _get_recs(i, top_n)}
            for i in range(len(org))]


@app.get("/recommend/download")
def download_single(organizer: str, top_n: int = 3):
    data = recommend(organizer=organizer, top_n=top_n)
    rows = [{"Organizer": organizer, "Rank": r["rank"], "Sponsor": r["sponsor_name"],
             "Industry": r["sponsor_Industry"], "Score": r["score"], "Why Recommended": r["why"]}
            for r in data["recommendations"]]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=recommendations_{organizer.replace(' ', '_')}.csv"})


@app.get("/recommend/all/download")
def download_all(top_n: int = 5):
    data = recommend_all(top_n=top_n)
    rows = [{"Organizer": item["organizer"], "Rank": r["rank"], "Sponsor": r["sponsor_name"],
             "Industry": r["sponsor_Industry"], "Score": r["score"], "Why Recommended": r["why"]}
            for item in data for r in item["recommendations"]]
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=all_recommendations.csv"})


# ── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True, reload_excludes=["*.pyc"])
