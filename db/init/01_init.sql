-- ai-service database initialization (runs once on first container start).
-- Creates extensions, schemas, and the two application roles:
--   ai_owner — migrations, ingestion, checkpointer setup (full DDL/DML in olist+app)
--   ai_app   — least-privilege role used by the agent query path
--              (SELECT-only on olist.*, INSERT/UPDATE/SELECT on app.*, no DDL, no DELETE)
-- Passwords below are LOCAL DEVELOPMENT credentials only.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto; -- gen_random_uuid()

CREATE SCHEMA IF NOT EXISTS olist;
CREATE SCHEMA IF NOT EXISTS app;

DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ai_owner') THEN
    CREATE ROLE ai_owner LOGIN PASSWORD 'ai_owner_dev';
  END IF;
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ai_app') THEN
    CREATE ROLE ai_app LOGIN PASSWORD 'ai_app_dev';
  END IF;
END
$$;

-- Owner: full control over both schemas.
GRANT ALL ON SCHEMA olist TO ai_owner;
GRANT ALL ON SCHEMA app TO ai_owner;

-- App role on olist (raw dataset): read-only, forever.
GRANT USAGE ON SCHEMA olist TO ai_app;
GRANT SELECT ON ALL TABLES IN SCHEMA olist TO ai_app;

-- App role on app schema: DML without DELETE, no DDL.
GRANT USAGE ON SCHEMA app TO ai_app;
GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA app TO ai_app;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA app TO ai_app;

-- Tables created LATER by ai_owner (ingestion, migrations, checkpointer setup)
-- must inherit the same grants — otherwise default privileges are tied to the
-- role that ran this script.
ALTER DEFAULT PRIVILEGES FOR ROLE ai_owner IN SCHEMA olist
  GRANT SELECT ON TABLES TO ai_app;
ALTER DEFAULT PRIVILEGES FOR ROLE ai_owner IN SCHEMA app
  GRANT SELECT, INSERT, UPDATE ON TABLES TO ai_app;
ALTER DEFAULT PRIVILEGES FOR ROLE ai_owner IN SCHEMA app
  GRANT USAGE ON SEQUENCES TO ai_app;
