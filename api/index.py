"""Vercel Serverless WSGI entrypoint."""

import os
import sys

# Ensure project root is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import tempfile

# In Vercel serverless environment, local filesystem is read-only except /tmp
if os.getenv("VERCEL") and not os.getenv("DATABASE_PATH"):
    os.environ["DATABASE_PATH"] = os.path.join(tempfile.gettempdir(), "nexa.db")

from app import app as application

app = application
