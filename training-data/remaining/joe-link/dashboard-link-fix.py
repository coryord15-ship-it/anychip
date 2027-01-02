import os
import webbrowser

BASE = r"D:\Dropbox\Dropbox\joe-link"
token_path = os.path.join(BASE, "token.txt")
link_path = os.path.join(BASE, "DASHBOARD-LINK.txt")

with open(token_path, "r", encoding="utf-8") as f:
    token = f.read().strip()

assert len(token) == 32, "unexpected token length: %d" % len(token)

url = "http://<tailscale-ip>:8799/dashboard?token=<redacted-secret>"

with open(link_path, "w", encoding="utf-8") as f:
    f.write(url + "\n")
print("link written")

webbrowser.open(url)
print("browser opened")
