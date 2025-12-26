#!/usr/bin/env python3
"""
Generate a self-signed SSL certificate for local HTTPS development.
This allows camera access from other devices on your network.
"""
import subprocess
import os

def generate_ssl_cert():
    cert_file = "cert.pem"
    key_file = "key.pem"
    
    if os.path.exists(cert_file) and os.path.exists(key_file):
        print("✅ SSL certificates already exist!")
        print(f"   - {cert_file}")
        print(f"   - {key_file}")
        return True
    
    print("🔐 Generating self-signed SSL certificate...")
    
    # Generate using openssl
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:4096",
        "-keyout", key_file,
        "-out", cert_file,
        "-days", "365",
        "-nodes",  # No password
        "-subj", "/CN=localhost/O=AI-Surveillance/C=US"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ SSL certificates generated successfully!")
            print(f"   - {cert_file}")
            print(f"   - {key_file}")
            print("\n⚠️  Note: Browsers will show a security warning for self-signed certs.")
            print("   Click 'Advanced' → 'Proceed anyway' to continue.")
            return True
        else:
            print(f"❌ Error: {result.stderr}")
            return False
    except FileNotFoundError:
        print("❌ OpenSSL not found. Please install OpenSSL first.")
        print("   macOS: brew install openssl")
        print("   Ubuntu: sudo apt install openssl")
        return False

if __name__ == "__main__":
    generate_ssl_cert()

