# AutoML Studio

**An SQL-Backed Data Cleaning, Entity Resolution, and Algorithm Benchmarking Pipeline**

Final-year BCA Project — Department of Computer Science, St. Berchmans College, Changanassery.

## Tech Stack
- **Frontend:** React.js (Vite), Axios, Tailwind CSS, Recharts
- **Backend:** Python, FastAPI, Pandas, NumPy, Scikit-Learn, RapidFuzz
- **Database & Storage:** Supabase (PostgreSQL + Object Storage)

## Project Structure
```text
automl-studio/
├── backend/       # FastAPI server, CSV profiler, ML & cleaning pipeline
└── frontend/      # React + Vite dashboard
```

## Local Setup

### 1. Backend (FastAPI)
Create `backend/.env` with your Supabase credentials:
```env
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_key
```

Then install dependencies and start the API:
```powershell
cd backend
py -m venv venv
.\venv\Scripts\pip install -r requirements.txt
.\venv\Scripts\uvicorn main:app --reload
```
API docs run at `http://127.0.0.1:8000/docs`.

### 2. Frontend (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```
App runs at `http://localhost:5173`.

## Sprint Roadmap

- [x] **Sprint 1 (Completed):** Git monorepo setup, FastAPI + React + Supabase integration, Module 1 (CSV upload, profiler & toxic column filter), and PostgreSQL tables (`datasets`, `experiment_logs`).
- [x] **Sprint 2 (Completed):** Module 2 (3-layer Hybrid Entity Resolution: text normalization, RapidFuzz fuzzy matching, and synonym alias mapping), interactive React Review & Approve UI, and Supabase Storage persistence (`cleaned_csvs`).
- [ ] **Sprint 3 (Not Started):** Module 3 (IQR, Z-Score & Isolation Forest outlier detection with Winsorize/drop/retain controls, mean/median/mode imputation, and categorical encoding) and Module 4 (leakage-free Scikit-Learn `Pipeline` & A/B Feature Scaling Comparator: Raw vs. `MinMaxScaler` vs. `StandardScaler` with Recharts comparison graphs).
- [ ] **Sprint 4 (Not Started):** Module 5 (auto-task Classification/Regression via 5-fold `GridSearchCV`, feature importance, dynamic live predictor form, and `.pkl` / `.csv` export).
- [ ] **Sprint 5 (Not Started):** Module 6 (Supabase SQL accuracy leaderboard, sorting/filtering, and end-to-end UI polish).
- [ ] **Sprint 6 (Not Started):** End-to-end testing on messy datasets, edge-case bug fixes, performance checks, and final README & documentation.
