-- ==============================================================================
-- Phase 3 Migration: Document Storage Path, Processing Statuses & Private Bucket
-- Safe, idempotent migration on existing Supabase schema (does NOT recreate tables).
-- ==============================================================================

-- 1. Add storage_path column to track the private Supabase Storage object key
ALTER TABLE public.documents
  ADD COLUMN IF NOT EXISTS storage_path text;

-- 2. Update processing_status constraint to support Phase 3 lifecycle statuses
--    ('uploaded', 'processing', 'completed', 'failed') while keeping backward
--    compatibility with Phase 2 statuses ('pending', 'processed').
ALTER TABLE public.documents
  DROP CONSTRAINT IF EXISTS documents_processing_status_check;

ALTER TABLE public.documents
  ADD CONSTRAINT documents_processing_status_check
  CHECK (
    processing_status = ANY (
      ARRAY[
        'uploaded'::text,
        'pending'::text,
        'processing'::text,
        'completed'::text,
        'processed'::text,
        'failed'::text
      ]
    )
  );

-- 3. Composite index for efficient user-scoped chunk lookup and deletion
CREATE INDEX IF NOT EXISTS idx_document_chunks_user_doc
  ON public.document_chunks (user_id, document_id);

-- 4. Ensure private Supabase Storage bucket `knowledge-documents` exists
INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES (
  'knowledge-documents',
  'knowledge-documents',
  false,
  26214400,
  ARRAY[
    'application/pdf',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    'application/vnd.openxmlformats-officedocument.presentationml.presentation',
    'text/plain'
  ]
)
ON CONFLICT (id) DO UPDATE
  SET public = false;
