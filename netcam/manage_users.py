#!/usr/bin/env python3
"""Create or update the restricted gateway user config (never stores plaintext).

Usage:
  python3 netcam/manage_users.py --config /path/users.json add alice --role viewer
  python3 netcam/manage_users.py --config /path/users.json disable alice
  python3 netcam/manage_users.py --config /path/users.json list

The password is read from stdin (or the EVENT_GATEWAY_PASSWORD environment variable) and
is never accepted as a command-line argument, so it cannot leak into the process list or
a shell history file.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from netcam.registration import invite, locked, save
from netcam.auth import ROLE_ADMIN, ROLE_VIEWER, hash_password  # noqa: E402


def load(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"users": []}


def read_password() -> str:
    env = os.environ.get("EVENT_GATEWAY_PASSWORD")
    if env:
        return env
    if sys.stdin.isatty():
        first = getpass.getpass("Password: ")
        second = getpass.getpass("Confirm: ")
        if first != second:
            raise SystemExit("passwords do not match")
        return first
    return sys.stdin.readline().rstrip("\n")


def main():
    p = argparse.ArgumentParser(description="Manage gateway users")
    p.add_argument("--config", required=True)
    sub = p.add_subparsers(dest="action", required=True)

    sub.add_parser("invite", help="issue a one-use viewer code valid for 24 hours")
    add = sub.add_parser("add", help="add or update a user")
    add.add_argument("username")
    add.add_argument("--role", choices=[ROLE_VIEWER, ROLE_ADMIN], default=ROLE_VIEWER)

    sub.add_parser("disable", help="disable a user").add_argument("username")
    sub.add_parser("enable", help="enable a user").add_argument("username")
    sub.add_parser("remove", help="remove a user").add_argument("username")
    sub.add_parser("list", help="list users")

    args = p.parse_args()
    path = Path(args.config)
    if args.action == "invite":
        print(invite(path))
        return
    with locked(path):
        manage(path, args)


def manage(path, args):
    data = load(path)
    users = {u["username"]: u for u in data.get("users", [])}

    if args.action == "add":
        password = read_password()
        if len(password) < 12:
            raise SystemExit("password must be at least 12 characters")
        users[args.username] = {
            "username": args.username,
            "role": args.role,
            "password_hash": hash_password(password),
            "disabled": False,
        }
        print(f"user {args.username!r} set with role {args.role}")
    elif args.action == "disable":
        if args.username not in users:
            raise SystemExit(f"unknown user: {args.username}")
        users[args.username]["disabled"] = True
        print(f"user {args.username!r} disabled")
    elif args.action == "enable":
        if args.username not in users:
            raise SystemExit(f"unknown user: {args.username}")
        users[args.username]["disabled"] = False
        print(f"user {args.username!r} enabled")
    elif args.action == "remove":
        if users.pop(args.username, None) is None:
            raise SystemExit(f"unknown user: {args.username}")
        print(f"user {args.username!r} removed")
    elif args.action == "list":
        for u in users.values():
            state = "disabled" if u.get("disabled") else "active"
            print(f"{u['username']}\t{u['role']}\t{state}")
        return

    data["users"] = list(users.values())
    save(path, data)
    print(f"wrote {path} (mode 0600)")


if __name__ == "__main__":
    main()
