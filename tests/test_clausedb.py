import random

import pytest
import torch

from nsat.clausedb import ClauseDB

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _check_occ(db):
    occ = {}
    for c in range(db.m):
        for l in db.clause(c):
            occ.setdefault(l, []).append(c)
    st, ln = db.occ_start.tolist(), db.occ_len.tolist()
    buf = db.occ_buf.tolist()
    for l in range(2 * db.n):
        assert sorted(buf[st[l] : st[l] + ln[l]]) == sorted(occ.get(l, []))
    o, p = db.occ.tolist(), db.occ_ptr.tolist()
    for l in range(2 * db.n):
        assert sorted(o[p[l] : p[l + 1]]) == sorted(occ.get(l, []))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(4))
def test_add_dedups_like_a_dict(device, seed):
    rng = random.Random(seed)
    n = 12
    rand_clause = lambda: rng.sample(range(2 * n), rng.randint(1, 5))
    orig = [sorted(rand_clause()) for _ in range(30)]
    db = ClauseDB(n, orig, device)
    key2id = {}
    for c in orig:
        key2id.setdefault(tuple(c), len(key2id))
    assert db.m == len(key2id)
    for _ in range(25):
        # batches mixing fresh clauses, permutations of DB clauses and in-batch repeats
        batch = []
        for _ in range(rng.randint(1, 40)):
            r = rng.random()
            if r < 0.3:
                c = list(db.clause(rng.randrange(db.m)))
            elif r < 0.45 and batch:
                c = list(rng.choice(batch))
            else:
                c = rand_clause()
            rng.shuffle(c)
            batch.append(c)
        flat = torch.tensor([l for c in batch for l in c], device=device)
        lens = torch.tensor([len(c) for c in batch], device=device)
        m0 = db.m
        ids, new = db.add(flat, lens)
        want = []
        for c in batch:
            want.append(key2id.setdefault(tuple(sorted(c)), len(key2id)))
        assert ids.tolist() == want
        assert new.tolist() == list(range(m0, db.m)) and db.m == len(key2id)
        for c, i in zip(batch, want):
            assert db.clause(i) == sorted(c)
    _check_occ(db)


def test_hash_collision_is_harmless(monkeypatch):
    """With a constant hash every lookup collides; verification must keep ids exact."""
    monkeypatch.setattr(ClauseDB, "_hash", lambda self, L, seg, pos, k: torch.zeros(k, dtype=torch.long))
    db = ClauseDB(5, [[0, 2], [1, 3], [0, 2]], "cpu")
    ids, _ = db.add(torch.tensor([2, 0, 4, 1, 3]), torch.tensor([2, 1, 2]))
    assert db.clause(int(ids[0])) == [0, 2] and db.clause(int(ids[1])) == [4]
    assert db.clause(int(ids[2])) == [1, 3]
