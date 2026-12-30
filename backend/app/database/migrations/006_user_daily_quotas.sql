-- ==============================================================================
-- Phase 12 Migration: Per-User Daily AI Quota Tracking
-- Safe, idempotent migration storing daily feature counts per authenticated user.
-- ==============================================================================

CREATE TABLE IF NOT EXISTS public.user_daily_usage (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL,
    usage_date date NOT NULL,
    feature varchar(50) NOT NULL,
    count integer NOT NULL DEFAULT 0 CHECK (count >= 0),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_user_daily_usage_user_date_feature UNIQUE (user_id, usage_date, feature)
);

CREATE INDEX IF NOT EXISTS idx_user_daily_usage_user_date
    ON public.user_daily_usage (user_id, usage_date);

ALTER TABLE public.user_daily_usage ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'user_daily_usage'
          AND policyname = 'user_daily_usage_select_own'
    ) THEN
        CREATE POLICY user_daily_usage_select_own
            ON public.user_daily_usage FOR SELECT
            USING (auth.uid() = user_id);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'user_daily_usage'
          AND policyname = 'user_daily_usage_insert_own'
    ) THEN
        CREATE POLICY user_daily_usage_insert_own
            ON public.user_daily_usage FOR INSERT
            WITH CHECK (auth.uid() = user_id);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'user_daily_usage'
          AND policyname = 'user_daily_usage_update_own'
    ) THEN
        CREATE POLICY user_daily_usage_update_own
            ON public.user_daily_usage FOR UPDATE
            USING (auth.uid() = user_id)
            WITH CHECK (auth.uid() = user_id);
    END IF;
END $$;
