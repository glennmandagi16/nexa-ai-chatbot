"""Vercel Serverless WSGI entrypoint."""

import os
import sys
import tempfile
from urllib.parse import parse_qs, urlencode

# Ensure project root is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# In Vercel serverless environment, local filesystem is read-only except /tmp
if os.getenv("VERCEL") and not os.getenv("DATABASE_PATH"):
    os.environ["DATABASE_PATH"] = os.path.join(tempfile.gettempdir(), "nexa.db")

from werkzeug.middleware.proxy_fix import ProxyFix
from app import app as application


class VercelPathFixMiddleware:
    """WSGI middleware ensuring proper PATH_INFO routing on Vercel Serverless Functions.

    When Vercel rewrites requests to /api/index, PATH_INFO can be set to /api/index
    or /api/index.py, hiding the user's intended route. This middleware inspects
    __path (passed via rewrite destination) or headers to restore the true PATH_INFO.
    """

    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path_info = environ.get("PATH_INFO", "")
        qs = environ.get("QUERY_STRING", "")
        params = parse_qs(qs, keep_blank_values=True)

        # 1. Primary mechanism: __path query parameter from Vercel rewrite
        if "__path" in params:
            raw_val = params["__path"][0] if params["__path"] else ""
            orig_path = raw_val.strip() if raw_val else "/"
            if not orig_path.startswith("/"):
                orig_path = "/" + orig_path
            environ["PATH_INFO"] = orig_path
            # Strip __path so it does not pollute request.args in Flask
            clean_params = {k: v for k, v in params.items() if k != "__path"}
            environ["QUERY_STRING"] = urlencode(clean_params, doseq=True)
        # 2. If PATH_INFO is the script itself (e.g. /api/index or /api/index.py)
        elif path_info in ("/api/index.py", "/api/index", "api/index.py", "/api"):
            header_path = (
                environ.get("HTTP_X_FORWARDED_PATH")
                or environ.get("HTTP_X_MATCHED_PATH")
                or environ.get("REQUEST_URI")
            )
            if header_path and header_path not in ("/api/index.py", "/api/index", "api/index.py", "/api"):
                clean = header_path.split("?")[0]
                if not clean.startswith("/"):
                    clean = "/" + clean
                environ["PATH_INFO"] = clean
            else:
                environ["PATH_INFO"] = "/"
        # 3. If prefixed with /api/index or /api/index.py
        elif path_info.startswith("/api/index.py/"):
            environ["PATH_INFO"] = path_info[len("/api/index.py"):] or "/"
        elif path_info.startswith("/api/index/"):
            environ["PATH_INFO"] = path_info[len("/api/index"):] or "/"

        return self.wsgi_app(environ, start_response)


# Apply proxy fix for HTTPS / host forwarding, followed by the path fix middleware
application.wsgi_app = ProxyFix(application.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
application.wsgi_app = VercelPathFixMiddleware(application.wsgi_app)

app = application
