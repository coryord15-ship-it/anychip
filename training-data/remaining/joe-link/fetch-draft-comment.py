import sys
p = r"D:\YourProject\gpu-driver-research\windows\fix-test-20261130-16496-16616\run-20261130-101114\DRAFT-COMMENT-16496.md"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
print("=== DRAFT COMMENT FILE ===")
with open(p, encoding="utf-8") as f:
    print(f.read())
print("=== END ===")
