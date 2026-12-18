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

- [x] **Sprint 1 (Complete):** Monorepo setup, Supabase integration, hardened Module 1 CSV profiler & toxic column detection
- [x] **Sprint 2 (Complete):** Hybrid entity resolution (format normalization, synonyms, RapidFuzz), structural hygiene & interactive audit UI
- [ ] **Sprint 3:** Leak-free imputation/encoding pipeline, outlier handling, multi-model training, hyperparameter tuning & SQL-backed experiment leaderboard
- [ ] **Sprint 4:** Model export, UI polish, end-to-end testing & documentation
