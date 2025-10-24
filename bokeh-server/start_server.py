#!/usr/bin/env python3
# start_server.py - Server startup script with download capabilities
import os
import sys
from bokeh.server.server import Server
from bokeh.application import Application
from bokeh.application.handlers import ScriptHandler
from tornado.web import RequestHandler
import zipfile
import io

# Import the HTTP handlers from main.py
sys.path.append('web-app')
from main import FileDownloadHandler, BulkDownloadHandler

def main():
    print("Starting NinjaNIRS Bokeh server with file download capabilities...")
    
    # Define custom routes for file downloads
    extra_patterns = [
        (r"/api/download/([^/]+)/([^/]+)", FileDownloadHandler),
        (r"/api/bulk/([^/]+)", BulkDownloadHandler),
    ]
    
    # Create the application using ScriptHandler instead of create_from_filename
    app_path = os.path.join("web-app", "main.py")
    handler = ScriptHandler(filename=app_path)
    app = Application(handler)
    
    # Start server with custom routes
    server = Server(
        {'/': app},
        extra_patterns=extra_patterns,
        port=5006,
        allow_websocket_origin=["ninja-pi.local:5006", "localhost:5006", "*"],
        # Increase timeouts for large file downloads
        io_loop=None,  # Use default IOLoop
        check_unused_sessions_milliseconds=15000,
        unused_session_lifetime_milliseconds=60000
    )
    
    print("Server starting on http://localhost:5006")
    print("Also accessible at http://ninja-pi.local:5006")
    print("File download endpoints:")
    print("  - /api/download/{date}/{filename} - Download single file")
    print("  - /api/bulk/{date} - Download all files as ZIP")
    print("\nPress Ctrl+C to stop the server")
    
    try:
        server.start()
        server.io_loop.start()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.stop()

if __name__ == "__main__":
    main()