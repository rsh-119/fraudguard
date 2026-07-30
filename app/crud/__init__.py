"""Core (non-ORM) data-access helpers for Phase 3 admin features.

Each function takes a SQLAlchemy Core Connection (see app.deps.get_conn) and runs explicit
select()/insert()/update() statements. No ORM session/identity map — consistent with the
Phase 2 persistence layer and the project's "no heavy ORM" rule.
"""
