#!/usr/bin/env python3
"""Mutation runner for M5-PERS-003. Private copy: ~/workspace/mut-b2-w1-pers003."""
import os
import re
import shutil
import subprocess

MUT = os.path.expanduser("~/workspace/mut-b2-w1-pers003")
BUILD = os.path.expanduser("~/workspace/mut-b2-w1-pers003-build")
TEST = os.path.join(BUILD, "persistence_item_integrity_test")
PERS = os.path.join(MUT, "engine/server/persistence")

MUTANTS = [
    ("M1", "txn_items.cpp",
     "ok = store_->ItemExists(item) && store_->OwnerOf(item) == fromOwner &&",
     "ok = store_->ItemExists(item) && true && // MUT: skip owner check",
     "Transfer skips owner check",
     "Dupe_E10_WrongOwner_Rejected"),
    ("M2", "txn_items.cpp",
     "(store_ != nullptr) && !store_->ItemExists(item);",
     "(store_ != nullptr) && true; // MUT: skip existence check",
     "Create skips existence check",
     "Dupe_E06_CreateExistingId_Rejected"),
    ("M3", "item_store_mem.cpp",
     "OpRecord r;\n    r.op = e.opId;\n    r.outcome = outcome;\n    ops_.PushBack(r);",
     "// MUT: do not record op",
     "ApplyAndRecord does not record op",
     "ItemTxn_RetrySameOpId_DuplicateNoEffect"),
    ("M4", "txn_items.cpp",
     "ok = store_->ItemExists(item) && from == kMailEscrowOwner;",
     "ok = store_->ItemExists(item); // MUT: allow claim from anywhere",
     "Claim allows claim from non-escrow",
     "ItemTxn_ClaimWithoutMail_Rejected"),
    ("M5", "audit_log.cpp",
     "void AuditLog::Append(const ItemJournalEntry& e) noexcept {\n    entries_.PushBack(e);\n}",
     "void AuditLog::Append(const ItemJournalEntry& e) noexcept {\n    (void)e; // MUT: no-op\n}",
     "AuditLog::Append is no-op",
     "Audit_EveryAction_JournaledWithActorAndIds"),
    ("M6", "txn_items.cpp",
     "if (store_->HasOp(op)) {\n        return TxnOutcome::Duplicate;\n    }",
     "if (store_->HasOp(op)) {\n        if (journal_ != nullptr) journal_->Append(ItemJournalEntry{}); // MUT\n        return TxnOutcome::Duplicate;\n    }",
     "Duplicate re-journals",
     "ItemTxn_RetrySameOpId_DuplicateNoEffect"),
    ("M7", "item_store_mem.cpp",
     "case ItemOpType::Transfer:\n        case ItemOpType::Claim:\n            s->owner = e.toOwner;",
     "case ItemOpType::Transfer:\n        case ItemOpType::Claim:\n            s->owner = e.fromOwner; // MUT: wrong owner",
     "ApplyEntry sets wrong owner on transfer",
     "ItemTxn_Create_ThenTransfer_Committed"),
    ("M8", "char_store.cpp",
     'if (!batcher_.Stage("inv_set", ip, 4)) return false;',
     '// MUT: skip inv_set\n        (void)ip;',
     "SaveCharacter skips inventory",
     "CharStore_CreateSaveLoad_RoundTrip"),
    ("M9", "txn_items.h",
     "++seq_;",
     "// MUT: no increment",
     "ItemIdGen never increments",
     "ItemIdGen_MintsUnique64Bit"),
    ("M10", "item_store_mem.cpp",
     "u32 ItemStoreMem::QuantityOf(ItemId id) const noexcept {\n    const ItemState* s = Find(id);\n    return s != nullptr ? s->qty : 0;\n}",
     "u32 ItemStoreMem::QuantityOf(ItemId id) const noexcept {\n    (void)id; return 0; // MUT\n}",
     "QuantityOf always returns 0",
     "ItemTxn_Create_ThenTransfer_Committed"),
]

results = []
for mid, fname, old, new, desc, catcher in MUTANTS:
    path = os.path.join(PERS, fname)
    pristine = os.path.join(MUT, "pristine/engine/server/persistence", fname)
    src = open(path).read()
    if old not in src:
        print(f"{mid}: PATTERN NOT FOUND", flush=True)
        results.append((mid, "SKIP", desc))
        continue
    open(path, "w").write(src.replace(old, new, 1))
    b = subprocess.run(
        ["cmake", "--build", BUILD, "--target", "persistence_item_integrity_test", "-j4"],
        capture_output=True, text=True,
        env={**os.environ, "TMPDIR": os.path.expanduser("~/workspace/tmp"),
             "CPLUS_INCLUDE_PATH": "~/.sodium/usr/include",
             "LIBRARY_PATH": "~/.sodium/usr/lib/x86_64-linux-gnu"})
    if b.returncode != 0:
        print(f"{mid}: BUILD FAILED", flush=True)
        results.append((mid, "BUILD-FAIL", desc))
        shutil.copy(pristine, path)
        continue
    t = subprocess.run([TEST], capture_output=True, text=True, timeout=300)
    out = t.stdout + t.stderr
    m = re.search(r"(\d+) test\(s\) run, (\d+) passed, (\d+) failed", out)
    status = "CAUGHT" if (m and int(m.group(3)) > 0) or t.returncode != 0 else "SURVIVED"
    print(f"{mid}: {status} — {desc} (expect: {catcher})", flush=True)
    results.append((mid, status, desc))
    shutil.copy(pristine, path)

subprocess.run(["cmake", "--build", BUILD, "--target", "persistence_item_integrity_test", "-j4"],
               capture_output=True,
               env={**os.environ, "TMPDIR": os.path.expanduser("~/workspace/tmp"),
                    "CPLUS_INCLUDE_PATH": "~/.sodium/usr/include",
                    "LIBRARY_PATH": "~/.sodium/usr/lib/x86_64-linux-gnu"})
caught = sum(1 for r in results if r[1] == "CAUGHT")
print(f"\n{caught}/{len(results)} caught", flush=True)
