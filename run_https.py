#!/usr/bin/env python3
"""
Run the AI Surveillance server with HTTPS support.
This enables camera access from mobile devices and other computers.

Usage:
    python run_https.py
    
Then access from other devices using:
    https://YOUR_IP:8443/mobile
"""
import os
import sys
import socket
import uvicorn

def get_local_ip():
    """Get the local IP address"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "localhost"

def main():
    cert_file = "cert.pem"
    key_file = "key.pem"
    
    # Check if SSL certs exist
    if not os.path.exists(cert_file) or not os.path.exists(key_file):
        print("🔐 SSL certificates not found. Generating...")
        import generate_ssl
        if not generate_ssl.generate_ssl_cert():
            print("\n❌ Could not generate SSL certificates.")
            print("   Falling back to HTTP (camera access limited to localhost)")
            cert_file = None
            key_file = None
    
    local_ip = get_local_ip()
    port = 8443  # HTTPS typically uses 443, but 8443 for dev
    
    print("\n" + "=" * 60)
    print("🎥 AI Surveillance System - HTTPS Server")
    print("=" * 60)
    
    if cert_file:
        print(f"\n✅ HTTPS enabled - Camera access works from any device!")
        print(f"\n📱 Access from other devices:")
        print(f"   https://{local_ip}:{port}/mobile")
        print(f"\n💻 Access from this computer:")
        print(f"   https://localhost:{port}/mobile")
        print(f"   https://localhost:{port}/")
        print(f"\n⚠️  Browser will show security warning (self-signed cert)")
        print(f"   Click 'Advanced' → 'Proceed anyway'")
    else:
        port = 8000
        print(f"\n⚠️  Running in HTTP mode (camera limited to localhost)")
        print(f"\n💻 Access: http://localhost:{port}/mobile")
    
    print("\n" + "=" * 60)
    print("Press Ctrl+C to stop the server")
    print("=" * 60 + "\n")
    
    # Run server
    if cert_file:
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=port,
            ssl_keyfile=key_file,
            ssl_certfile=cert_file,
            reload=False
        )
    else:
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=port,
            reload=False
        )

if __name__ == "__main__":
    main()

