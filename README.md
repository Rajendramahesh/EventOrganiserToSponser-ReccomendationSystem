# SponsorMatch — Sponsor Recommendation System
Event onboarding → ranked sponsor recommendations for event organizers

---

## Files
```
.
├── main.py           ← FastAPI backend (SBERT + FAISS logic + API)
├── index.html        ← Frontend (static UI)
└── requirements.txt  ← Python dependencies
```

---

## Setup & Run (One Time)

### Step 1 — Install Python dependencies
```bash
pip install -r requirements.txt
```
> First run will also download the SBERT model (`all-MiniLM-L6-v2`, ~80MB). This happens automatically on startup.

### Step 2 — Start the backend
```bash
uvicorn main:app --reload
```
You should see:
```
Loading SBERT model...
Building index from GitHub data...
Ready!
```

### Step 3 — Open the frontend
Open `http://localhost:8000/` (FastAPI serves `index.html` there).

---

## Usage

### Tab 1 — Find Sponsors
1. Click any organizer card to select them
2. Set how many recommendations you want (Top N)
3. Click **Get Recommendations →**
4. Click **Download CSV** to save results

### Tab 2 — All Recommendations
1. Set Top N per organizer
2. Click **Generate All →**
3. See full table of all organizer × sponsor matches
4. Click **Download CSV** to save the full table

### Refresh Data Button (top right)
When your boss updates the CSV files on GitHub,
click **Refresh Data** — the system will re-fetch
the latest data and rebuild the index automatically.
No restart needed.

---
## Detailed Use Case

### Problem
Event organizers need the right sponsors fast, but sponsor fit is hard to judge using only keywords. SponsorMatch helps by ranking sponsors using:
- the organizer’s event “domain” (vision + target industry)
- expected audience size
- expected event frequency

### Primary actors
- **Event Organizer**: creates/enters an event profile (in the MVP, event profiles come from the preloaded organizer CSV and are selected by clicking a card).
- **Sponsors**: represented by their “About” text and preferred event traits (industry, audience size, frequency).

### What the organizer provides (MVP inputs)
In this current version, the organizer “event onboarding” is represented by selecting an organizer card from the UI. Each card is built from these organizer fields:
- `Vision` (text)
- `Industry_targeted` (text/domain)
- `Avg_attendees` (audience size)
- `Events_freq` (frequency)
- (optional display fields) `Digital_reach_range`, `Event_type`

### What the system needs (sponsor profiles)
Sponsors are represented using these sponsor fields:
- `About` (text)
- `Industry` (domain)
- `pref_avg_attendees` (preferred audience size)
- `Pref_event_freq` (preferred frequency)

### End-to-end flow (MVP)
1. **Organizer onboarding / selection**
   - Organizer selects an event profile by clicking an organizer card in **Tab 1**.
2. **System generates a match query**
   - The system builds a combined representation for the selected organizer using text (vision + industry) plus normalized numeric features (audience size + frequency).
3. **Rank sponsors**
   - It returns the **Top-N** sponsors for that organizer, along with a `score` and a human-readable `why` explanation.
4. **Organizer downloads results**
   - The organizer can download the ranked matches as a CSV.
5. **Bulk mode**
   - In **Tab 2**, the organizer can generate recommendations for **all organizer profiles** (top N per organizer) and download the full table.

---
## Current MVP API (what the frontend calls)

- `GET /health` → `{"ready": boolean}` indicating whether SBERT + FAISS index are built
- `GET /data` → lists organizer profiles and sponsor profiles used for matching
- `POST /refresh` → re-fetches the organizer/sponsor CSVs from GitHub and rebuilds the FAISS index
- `GET /recommend?organizer=<Name>&top_n=<int>` → ranked sponsor matches for one organizer
- `GET /recommend/all?top_n=<int>` → ranked matches for every organizer
- `GET /recommend/download?organizer=<Name>&top_n=<int>` → streamed CSV for one organizer
- `GET /recommend/all/download?top_n=<int>` → streamed CSV for all organizers

---
## Matching logic (how the ranking is computed)

SponsorMatch combines semantic similarity with structured numeric fit.

### 1) Text features
- Organizer text: `org_text = Vision + " " + Industry_targeted`
- Sponsor text: `sponsor_text = About + " " + Industry`

Both are embedded with **SBERT**.

### 2) Numeric features
The numeric fields are mapped into discrete bins, then normalized:
- Audience size bins (`Avg_attendees` / `pref_avg_attendees`):
  - `< 100` → `50`
  - `100 - 500` → `300`
  - `500 - 1000` → `750`
  - `> 1000` → `1500`
- Frequency bins (`Events_freq` / `Pref_event_freq`):
  - `Weekly` → `52`
  - `Monthly` → `12`
  - `Quarterly` → `4`
  - `Quaterly` → `4` (typo handled)
  - `Annually` → `1`

These are then normalized to a 0..1 range across the combined dataset.

### 3) Weighted vector construction
SponsorMatch forms the final vectors as a weighted concatenation:
- `W_TEXT = 0.60`
- `W_AUDIENCE = 0.25`
- `W_FREQ = 0.15`

Concretely: the embedded text is scaled by `W_TEXT`, and the normalized audience + frequency features are scaled by their respective weights, then concatenated into one vector.

### 4) Similarity search with FAISS
- The backend uses a **FAISS** CPU index: `IndexFlatIP`
- Vectors are L2-normalized, so **inner product** behaves like cosine similarity
- The system returns the top matches by descending similarity score

### 5) “Why Recommended” explanation
Each recommendation includes a `why` string built with simple heuristics first:
- If the organizer’s `Industry_targeted` appears in the sponsor’s combined sponsor text, it adds: `Industry match (...)`
- If `Avg_attendees == pref_avg_attendees`, it adds: `Audience size fit`
- If `Events_freq` equals `Pref_event_freq` (case-insensitive), it adds: `Frequency match`
- If none of those trigger, it falls back to: `Semantic similarity`

---
## Tech Used

- **Backend (API)**: `FastAPI`
- **Run server**: `uvicorn`
- **CORS**: `CORSMiddleware`
- **Data processing**: `pandas`, `numpy`
- **Embeddings / semantic matching**: `sentence-transformers` (SBERT), model `all-MiniLM-L6-v2`
- **Vector search**: `faiss-cpu` (`IndexFlatIP`)
- **CSV download**: `StreamingResponse`
- **Frontend UI**: `index.html` with Tailwind CSS CDN + vanilla JavaScript `fetch`
- **Data source**: organizer/sponsor CSVs loaded from GitHub “raw” URLs

---

## Notes
- Backend runs on http://localhost:8000
- The frontend calls the backend via the same origin (load via `http://localhost:8000/`)
- The SBERT model is downloaded once and cached locally after first run
