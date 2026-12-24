-- ==============================================================================
-- Phase 6 Migration: Extend study_materials for LangGraph Research Agent Sessions
-- Safe, idempotent migration reusing the existing RLS-protected `study_materials` table.
-- ==============================================================================

ALTER TABLE public.study_materials
  DROP CONSTRAINT IF EXISTS study_materials_material_type_check;

ALTER TABLE public.study_materials
  ADD CONSTRAINT study_materials_material_type_check
  CHECK (
    material_type = ANY (
      ARRAY[
        'mcq'::text,
        'flashcard'::text,
        'short_answer'::text,
        'revision_notes'::text,
        'quiz'::text,
        'summary'::text,
        'comparison'::text,
        'research_report'::text,
        'agent_session'::text,
        'agent_report'::text
      ]
    )
  );
