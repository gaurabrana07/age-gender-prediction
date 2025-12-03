#!/usr/bin/env python
"""
Start the web application (backend + instructions for frontend).

Usage:
    python start_webapp.py
    python start_webapp.py --port 8000 --host 0.0.0.0
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description='Start Age-Gender Prediction Web App')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='Host to bind to')
    parser.add_argument('--port', type=int, default=8000,
                        help='Port to bind to')
    parser.add_argument('--reload', action='store_true',
                        help='Enable auto-reload for development')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of worker processes')
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("\n" + "="*60)
    print("Age-Gender Prediction Web Application")
    print("="*60)
    
    # Check if model exists
    model_path = Path("checkpoints/best_model.pth")
    if not model_path.exists():
        print("\n⚠️  Warning: No trained model found at checkpoints/best_model.pth")
        print("   The server will start but predictions will fail.")
        print("   Run training first: python train_model.py")
    
    print(f"\n🚀 Starting backend server at http://{args.host}:{args.port}")
    print(f"   API docs available at http://localhost:{args.port}/docs")
    print("\n📱 To start the frontend (in a new terminal):")
    print("   cd webapp/frontend")
    print("   npm install  # first time only")
    print("   npm run dev")
    print(f"\n🌐 Then open http://localhost:3000 in your browser")
    print("\n" + "="*60 + "\n")
    
    # Change to backend directory
    backend_dir = Path(__file__).parent / "webapp" / "backend"
    os.chdir(backend_dir)
    
    # Build uvicorn command
    cmd = [
        sys.executable, "-m", "uvicorn",
        "main:app",
        "--host", args.host,
        "--port", str(args.port),
    ]
    
    if args.reload:
        cmd.append("--reload")
    
    if args.workers > 1:
        cmd.extend(["--workers", str(args.workers)])
    
    # Run uvicorn
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n\nServer stopped.")


if __name__ == '__main__':
    main()
