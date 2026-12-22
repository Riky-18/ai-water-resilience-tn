"""Create or promote an Admin user interactively (never takes password as CLI arg)."""

from __future__ import annotations

import getpass
import sys
from pathlib import Path

from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.auth.passwords import hash_password, validate_password_strength
from backend.app.database.models import Role, User
from backend.app.database.session import get_db, init_db


def main() -> int:
    init_db()
    email = input("Admin email: ").strip().lower()
    if not email or "@" not in email:
        print("ERROR: Valid email is required.", file=sys.stderr)
        return 1

    password = getpass.getpass("Admin password (min 12 chars): ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        print("ERROR: Passwords do not match.", file=sys.stderr)
        return 1
    try:
        validate_password_strength(password)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    pw_hash = hash_password(password)
    db = next(get_db())
    try:
        admin_role = db.scalar(select(Role).where(Role.name == "Admin"))
        if admin_role is None:
            print("ERROR: Admin role missing in database.", file=sys.stderr)
            return 1

        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            user = User(email=email, password_hash=pw_hash, role_id=admin_role.id, active=True)
            db.add(user)
            db.commit()
            print(f"Created Admin account: {email}")
        else:
            user.password_hash = pw_hash
            user.role_id = admin_role.id
            user.active = True
            db.commit()
            print(f"Updated existing account to Admin: {email}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
