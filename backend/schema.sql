-- Enable UUID generation
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- 1. Uploaded & Profiled Datasets Metadata
CREATE TABLE IF NOT EXISTS datasets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename TEXT NOT NULL,
    raw_storage_url TEXT,
    cleaned_storage_path TEXT,
    row_count INTEGER,
    col_count INTEGER,
    toxic_columns JSONB DEFAULT '[]'::jsonb,
    profile_json JSONB,
    target_column TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Safe migrations for existing sample tables
ALTER TABLE datasets ADD COLUMN IF NOT EXISTS raw_storage_url TEXT;
ALTER TABLE datasets ADD COLUMN IF NOT EXISTS cleaned_storage_path TEXT;
ALTER TABLE datasets ADD COLUMN IF NOT EXISTS toxic_columns JSONB DEFAULT '[]'::jsonb;
ALTER TABLE datasets ADD COLUMN IF NOT EXISTS profile_json JSONB;
ALTER TABLE datasets ADD COLUMN IF NOT EXISTS target_column TEXT;

-- 2. AutoML Benchmarking & Experiment Logs
CREATE TABLE IF NOT EXISTS experiment_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id UUID NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    task_type TEXT NOT NULL CHECK (task_type IN ('classification', 'regression')),
    hyperparameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics JSONB NOT NULL,
    training_time_ms INTEGER,
    model_artifact_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_experiment_logs_dataset_id
    ON experiment_logs(dataset_id);