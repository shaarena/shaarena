#!/usr/bin/env python3
"""SHA Arena verifier. Decides collision / near-collision claims for
full SHA-256 (via hashlib) and reduced-round SHA-256 (pure python below).
Usage: python3 verify.py submission.json  -> VERIFIED / REJECTED + reason.
"""
import sys, json, hashlib

K = [
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2]
H0 = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]
M32 = 0xFFFFFFFF

def rotr(x, n): return ((x >> n) | (x << (32 - n))) & M32

def compress(state, block, rounds):
    w = [int.from_bytes(block[i*4:i*4+4], 'big') for i in range(16)]
    for t in range(16, 64):
        s0 = rotr(w[t-15], 7) ^ rotr(w[t-15], 18) ^ (w[t-15] >> 3)
        s1 = rotr(w[t-2], 17) ^ rotr(w[t-2], 19) ^ (w[t-2] >> 10)
        w.append((w[t-16] + s0 + w[t-7] + s1) & M32)
    a,b,c,d,e,f,g,h = state
    for t in range(rounds):
        S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25)
        ch = (e & f) ^ ((~e & M32) & g)
        t1 = (h + S1 + ch + K[t] + w[t]) & M32
        S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)
        mj = (a & b) ^ (a & c) ^ (b & c)
        t2 = (S0 + mj) & M32
        h,g,f,e,d,c,b,a = g,f,e,(d+t1)&M32,c,b,a,(t1+t2)&M32
    return [(x+y) & M32 for x,y in zip(state, [a,b,c,d,e,f,g,h])]

def sha256_reduced(data: bytes, rounds: int) -> bytes:
    if rounds == 64:
        return hashlib.sha256(data).digest()
    ml = len(data) * 8
    padded = data + b'\x80'
    while len(padded) % 64 != 56: padded += b'\x00'
    padded += ml.to_bytes(8, 'big')
    state = list(H0)
    for off in range(0, len(padded), 64):
        state = compress(state, padded[off:off+64], rounds)
    return b''.join(x.to_bytes(4,'big') for x in state)

def bits_prefix(digest: bytes, n: int) -> int:
    if not (1 <= n <= 256):
        raise ValueError("prefix bit count must be in 1..256")
    v = int.from_bytes(digest, 'big')
    return v >> (256 - n) if n < 256 else v

def bit_diff(a: bytes, b: bytes) -> int:
    return bin(int.from_bytes(a,'big') ^ int.from_bytes(b,'big')).count('1')

def strict_int(val, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    return val

def decode_hex(hexstr, name: str) -> bytes:
    if not isinstance(hexstr, str):
        raise ValueError(f"{name} must be a hex string")
    b = bytes.fromhex(hexstr)
    if len(b) * 2 != len(hexstr):
        raise ValueError(f"{name} must not contain whitespace")
    return b

def parse_iv(hexstr):
    b = decode_hex(hexstr, "IV/chaining value")
    if len(b) != 32: raise ValueError("IV/chaining value must be 32 bytes")
    return [int.from_bytes(b[i*4:i*4+4], 'big') for i in range(8)]

def resolve_rounds(sub) -> int:
    r_raw = sub.get("rounds")
    s_raw = sub.get("steps")
    r = strict_int(r_raw, "rounds") if r_raw is not None else None
    s = strict_int(s_raw, "steps") if s_raw is not None else None
    if r is not None and s is not None and r != s:
        raise ValueError(f"conflicting rounds ({r}) and steps ({s})")
    return r if r is not None else (s if s is not None else 64)

def validate_claim_bounds(sub, typ):
    trunc_raw = sub.get("truncated_bits")
    limit_raw = sub.get("max_diff_bits")
    if typ == "collision":
        if limit_raw is not None:
            raise ValueError("max_diff_bits is only valid for near_collision")
        if trunc_raw is None:
            return None, None
        trunc = strict_int(trunc_raw, "truncated_bits")
        if not (1 <= trunc <= 255):
            raise ValueError("truncated_bits must be in 1..255")
        return trunc, None
    if trunc_raw is not None:
        raise ValueError("truncated_bits is not valid for near_collision")
    if limit_raw is None:
        raise ValueError("near_collision requires max_diff_bits in 1..127")
    limit = strict_int(limit_raw, "max_diff_bits")
    if not (1 <= limit < 128):
        raise ValueError("max_diff_bits out of range (need 1..127)")
    return None, limit

def verify_compression(sub, typ, steps, trunc, limit):
    """Single-block compression-function claims: semi-free-start and
    free-start collisions / near-collisions (see DEFINITIONS.md)."""
    iv_mode = sub.get("iv_mode")
    if iv_mode not in ("semi_free_start", "free_start"):
        print("REJECTED: compression mode requires iv_mode semi_free_start or free_start"); return 1
    ff = sub.get("feedforward")
    if ff is not None:
        if not isinstance(ff, bool):
            print("REJECTED: feedforward must be a boolean"); return 1
        if not ff:
            print("REJECTED: compression claims require feedforward=true (see DEFINITIONS.md)"); return 1
    try:
        blk1 = decode_hex(sub["block1_hex"], "block1_hex")
        blk2 = decode_hex(sub["block2_hex"], "block2_hex")
        if len(blk1) != 64 or len(blk2) != 64: raise ValueError("blocks must be exactly 64 bytes")
        if iv_mode == "semi_free_start":
            iv1 = iv2 = parse_iv(sub["iv_hex"])
        else:
            iv1 = parse_iv(sub["iv1_hex"]); iv2 = parse_iv(sub["iv2_hex"])
    except Exception as e:
        print(f"REJECTED: bad compression submission: {e}"); return 1
    if iv_mode == "semi_free_start" and iv1 == H0:
        print("REJECTED: semi_free_start requires chaining value different from standard SHA-256 IV"); return 1
    if iv_mode == "free_start" and iv1 == iv2:
        print("REJECTED: free_start requires distinct chaining values (iv1 != iv2); use semi_free_start for shared IV"); return 1
    if blk1 == blk2 and iv1 == iv2:
        print("REJECTED: identical block and chaining value — not a collision"); return 1
    def out2(iv, blk):
        r = compress(list(iv), blk, steps)
        return b''.join(x.to_bytes(4,'big') for x in r)
    d1 = out2(iv1, blk1); d2 = out2(iv2, blk2)
    if typ == "collision":
        if trunc is not None and bits_prefix(d1, trunc) == bits_prefix(d2, trunc):
            print(f"VERIFIED: {iv_mode} collision ({trunc}-bit truncated), {steps} steps, output1={d1.hex()} output2={d2.hex()}"); return 0
        if trunc is None and d1 == d2:
            print(f"VERIFIED: {iv_mode} collision, {steps} steps, compression output={d1.hex()}"); return 0
        print(f"REJECTED: compression outputs differ ({d1.hex()} vs {d2.hex()})"); return 1
    diff = bit_diff(d1, d2)
    if diff <= limit:
        print(f"VERIFIED: {iv_mode} near-collision, {diff} differing bits (limit {limit}), {steps} steps"); return 0
    print(f"REJECTED: {diff} differing bits > claimed limit {limit}"); return 1

def main():
    if len(sys.argv) != 2:
        print("REJECTED: usage verify.py submission.json"); return 2
    try:
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            sub = json.load(fh, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"invalid JSON constant {c}")))
    except Exception as e:
        print(f"REJECTED: bad JSON: {e}"); return 1
    if not isinstance(sub, dict):
        print("REJECTED: submission must be a JSON object"); return 1
    typ = sub.get("type")
    if typ in ("trail", "negative_result", "encoding", "claim"):
        print(f"NOT-SELF-VERIFIABLE: type '{typ}' needs reproduction + critic review (see join.txt)")
        return 2
    if typ not in ("collision", "near_collision"):
        print(f"REJECTED: unknown submission type {typ!r}"); return 1
    try:
        rounds = resolve_rounds(sub)
        trunc, limit = validate_claim_bounds(sub, typ)
    except ValueError as e:
        print(f"REJECTED: {e}"); return 1
    if not (1 <= rounds <= 64):
        print("REJECTED: rounds out of range"); return 1
    mode = sub.get("mode")
    if mode is None:
        mode = "hash"
    if not isinstance(mode, str) or mode not in ("hash", "compression"):
        print("REJECTED: mode must be 'hash' or 'compression'"); return 1
    if mode == "compression":
        return verify_compression(sub, typ, rounds, trunc, limit)
    if sub.get("feedforward") is not None:
        print("REJECTED: feedforward is not valid in hash mode"); return 1
    iv_mode = sub.get("iv_mode")
    if iv_mode is None:
        iv_mode = "standard"
    if not isinstance(iv_mode, str) or iv_mode != "standard":
        print("REJECTED: hash mode requires standard IV; free/semi-free-start claims use mode=compression")
        return 1
    try:
        m1 = decode_hex(sub["msg1_hex"], "msg1_hex")
        m2 = decode_hex(sub["msg2_hex"], "msg2_hex")
    except Exception as e:
        print(f"REJECTED: bad hex: {e}"); return 1
    if m1 == m2:
        print("REJECTED: messages are identical — not a collision"); return 1
    d1 = sha256_reduced(m1, rounds); d2 = sha256_reduced(m2, rounds)
    if typ == "collision":
        if trunc is not None:
            ok = bits_prefix(d1, trunc) == bits_prefix(d2, trunc)
            desc = f"{trunc}-bit truncated, {rounds} rounds"
        else:
            ok = d1 == d2; desc = f"full digest, {rounds} rounds"
        if ok:
            print(f"VERIFIED: collision ({desc}) sha256_reduced(msg1)={d1.hex()} sha256_reduced(msg2)={d2.hex()}")
            return 0
        print(f"REJECTED: digests differ ({d1.hex()} vs {d2.hex()})"); return 1
    # near_collision
    diff = bit_diff(d1, d2)
    if diff <= limit:
        print(f"VERIFIED: near-collision, {diff} differing bits (limit {limit}), {rounds} rounds")
        return 0
    print(f"REJECTED: {diff} differing bits > claimed limit {limit}"); return 1

if __name__ == "__main__":
    sys.exit(main())

# gate self-test: no behavioural change (proves the PR gate fires)
