"""
PostgreSQL implementation of UserRepository for user account persistence.

Implements the UserRepository ABC from repositories/interfaces.py, backing
user authentication and account management with the `users` table defined in
repositories/postgres/schema.sql.

Email lookups are case-insensitive; emails are stored lowercase to enforce
this at the schema level. The save method is idempotent and preserves
created_at on update.
"""

from __future__ import annotations

from typing import Optional

import asyncpg

from repositories.interfaces import UserRecord, UserRepository
from repositories.postgres.pool import PostgresConnectionPool


def _user_record_from_row(row: asyncpg.Record) -> UserRecord:
    """Convert a database row to a UserRecord domain object."""
    return UserRecord(
        user_id=row["user_id"],
        email=row["email"],
        password_hash=row["password_hash"],
        user_type=row["user_type"],
        is_active=row["is_active"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        full_name=row["full_name"],
        phone=row["phone"],
        location=row["location"],
        headline=row["headline"],
        bio=row["bio"],
        avatar_url=row["avatar_url"],
        company_name=row["company_name"],
        company_website=row["company_website"],
        company_role=row["company_role"],
    )


class PostgresUserRepository(UserRepository):
    """Durable storage for `UserRecord`. See
    repositories/postgres/schema.sql's `users` table."""

    def __init__(self, pool: PostgresConnectionPool) -> None:
        self._pool = pool

    async def save(self, record: UserRecord) -> UserRecord:
        """Insert or update by user_id. Idempotent, preserves created_at.

        Stores email in lowercase for case-insensitive lookups. Sets
        updated_at to the current timestamp on every write. Writes every
        profile field on the record, so a caller must pass the FULL desired
        state (fetch, `model_copy(update=...)`, then save - see
        `AuthService.update_profile`) rather than a sparse patch.
        """
        pool = await self._pool.get()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO users
                    (user_id, email, password_hash, user_type, is_active, created_at,
                     updated_at, full_name, phone, location, headline, bio, avatar_url,
                     company_name, company_website, company_role)
                VALUES ($1, $2, $3, $4, $5, $6, now(), $7, $8, $9, $10, $11, $12, $13, $14, $15)
                ON CONFLICT (user_id) DO UPDATE
                    SET email = EXCLUDED.email,
                        password_hash = EXCLUDED.password_hash,
                        user_type = EXCLUDED.user_type,
                        is_active = EXCLUDED.is_active,
                        updated_at = now(),
                        full_name = EXCLUDED.full_name,
                        phone = EXCLUDED.phone,
                        location = EXCLUDED.location,
                        headline = EXCLUDED.headline,
                        bio = EXCLUDED.bio,
                        avatar_url = EXCLUDED.avatar_url,
                        company_name = EXCLUDED.company_name,
                        company_website = EXCLUDED.company_website,
                        company_role = EXCLUDED.company_role
                RETURNING user_id, email, password_hash, user_type, is_active, created_at,
                          updated_at, full_name, phone, location, headline, bio, avatar_url,
                          company_name, company_website, company_role
                """,
                record.user_id,
                record.email.lower(),
                record.password_hash,
                record.user_type,
                record.is_active,
                record.created_at,
                record.full_name,
                record.phone,
                record.location,
                record.headline,
                record.bio,
                record.avatar_url,
                record.company_name,
                record.company_website,
                record.company_role,
            )
        return _user_record_from_row(row)

    async def get_by_email(self, email: str) -> Optional[UserRecord]:
        """Fetch user by email. Case-insensitive lookup.

        Returns None if not found. Normalizes the input email to lowercase
        for lookup consistency.
        """
        pool = await self._pool.get()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM users WHERE LOWER(email) = LOWER($1)",
                email,
            )
        return _user_record_from_row(row) if row is not None else None

    async def get_by_id(self, user_id: str) -> Optional[UserRecord]:
        """Fetch user by user_id.

        Returns None if not found. Never raises for absence.
        """
        pool = await self._pool.get()
        async with pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM users WHERE user_id = $1", user_id)
        return _user_record_from_row(row) if row is not None else None

    async def list_users(
        self,
        *,
        query: Optional[str] = None,
        user_type: Optional[str] = None,
        is_active: Optional[bool] = None,
    ) -> list[UserRecord]:
        pool = await self._pool.get()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM users
                WHERE ($1::text IS NULL OR user_type = $1)
                  AND ($2::boolean IS NULL OR is_active = $2)
                  AND (
                    $3::text IS NULL
                    OR email ILIKE '%' || $3 || '%'
                    OR full_name ILIKE '%' || $3 || '%'
                  )
                ORDER BY created_at DESC
                """,
                user_type,
                is_active,
                query,
            )
        return [_user_record_from_row(row) for row in rows]


__all__ = ["PostgresUserRepository"]
