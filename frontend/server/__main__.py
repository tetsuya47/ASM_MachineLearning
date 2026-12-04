"""Local dashboard runner and explicit offline account import."""
import argparse
import os
from pathlib import Path
from .settings import AuthSettings
from .service import AccountService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["serve", "seed", "seed-customers"], nargs="?", default="serve")
    parser.add_argument("--credentials-csv", type=Path)
    args = parser.parse_args()
    if args.command == "seed":
        if args.credentials_csv is None:
            parser.error("seed requires --credentials-csv")
        service = AccountService(AuthSettings.from_env())
        service.initialize()
        try:
            result = service.seed_csv(args.credentials_csv)
        except Exception:
            parser.exit(1, "Import failed. Check roster format and ensure the account database is empty. No existing account was overwritten.\n")
        print(f"ACCOUNTS_CREATED: admin={result['admin']}, users={result['users']}")
        profiles = service.seed_customer_profiles()
        print(f"SAMPLE_CUSTOMERS: inserted={profiles['inserted']}, preserved={profiles['preserved']}")
    elif args.command == "seed-customers":
        service = AccountService(AuthSettings.from_env())
        service.initialize()
        try:
            profiles = service.seed_customer_profiles()
        except Exception:
            parser.exit(1, "Customer import failed. Check the bundled dataset and ensure user01-user20 exist. Existing profiles are never overwritten.\n")
        print(f"SAMPLE_CUSTOMERS: inserted={profiles['inserted']}, preserved={profiles['preserved']}")
    else:
        import uvicorn
        from .app import create_app
        uvicorn.run(create_app(), host="127.0.0.1", port=int(os.getenv("PORT", "8050")), access_log=False)


if __name__ == "__main__":
    main()
