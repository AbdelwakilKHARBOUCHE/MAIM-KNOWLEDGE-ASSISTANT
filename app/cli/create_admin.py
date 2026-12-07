
from getpass import getpass

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.security import hash_password
from app.db.database import SessionLocal
from app.db.models import User


email_adapter = TypeAdapter(EmailStr)


def main():
    print("\nMAIM Knowledge Assistant — Admin Bootstrap")
    print("-------------------------------------------")

    email = input("Admin email: ").strip()

    try:
        email = str(email_adapter.validate_python(email)).lower()
    except ValidationError:
        print("Invalid email address.")
        return

    password = getpass("Admin password: ")
    confirmation = getpass("Confirm password: ")

    if len(password) < 12 or len(password) > 128:
        print("Password must contain between 12 and 128 characters.")
        return

    if password != confirmation:
        print("Passwords do not match.")
        return

    db = SessionLocal()

    try:
        existing_user = db.scalar(
            select(User).where(User.email == email)
        )

        if existing_user:
            print("An account with this email already exists.")
            return

        admin = User(
            email=email,
            password_hash=hash_password(password),
            role="admin",
            is_active=True,
        )

        db.add(admin)
        db.commit()

        print(f"\nAdmin account created successfully: {email}")

    except IntegrityError:
        db.rollback()
        print("An account with this email already exists.")

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()

