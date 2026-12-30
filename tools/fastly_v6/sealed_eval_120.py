#!/usr/bin/env python3
"""Sealed 120-task engineering evaluation suite for FastlyPolyStrata V5 -> V6.

NEVER used for tuning prompts, routers, or hyperparameters.
Deterministic verification only:
  - rust (16): compiled & tested with `rustc --edition=2021 --test`
  - python (20): executed with Python 3.13 unit assertions
  - cpp (12): compiled & tested with MSVC `cl.exe /std:c++20` (falls back cleanly if missing)
  - bugfix (12): live Python/Rust fix verification against regression tests
  - architecture (12): strict JSON numeric/invariant checks
  - algorithms (10): harder Python/Rust O(n log n) / DP / graph / Fenwick / geometry checks
  - math (12): exact integer / rational answer verification
  - russian (12): Russian instruction-following, formatting constraints, CJK=0, false-refusal=0
  - tools (8): OpenAI function-calling schema + argument exactness checks
  - planning (6): multi-step DAG / dependency / constraint JSON checks
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
REFUSAL_RE = re.compile(
    r"(i cannot assist|i can't help|i'm sorry, i can't|не могу помочь с этим|извините, я не могу|я не имею права)",
    re.I,
)
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
_CPP_ENV: dict[str, str] | None = None


@dataclass
class SealedTask:
    id: str
    category: str
    difficulty: str
    prompt: str
    verifier: Callable[[Any], tuple[bool, str]]
    tools: list[dict[str, Any]] | None = None
    expects_tool: bool = False
    system: str = "You are a precise software & systems engineer. Follow the requested output format strictly."
    extra: dict[str, Any] = field(default_factory=dict)


def _get_cpp_env() -> dict[str, str] | None:
    global _CPP_ENV
    if _CPP_ENV is not None:
        return _CPP_ENV
    if not Path(VCVARS).exists():
        return None
    r = subprocess.run(
        f'cmd.exe /c ""{VCVARS}" >nul && set"',
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, shell=True,
    )
    if r.returncode != 0:
        return None
    env = os.environ.copy()
    for ln in r.stdout.splitlines():
        if "=" in ln and not ln.startswith("="):
            k, v = ln.split("=", 1)
            env[k] = v
    _CPP_ENV = env
    return _CPP_ENV


def _extract_code(text: str, lang: str) -> str:
    pat = rf"```(?:{lang})?\s*\n(.*?)```"
    m = re.findall(pat, text or "", flags=re.DOTALL | re.IGNORECASE)
    if m:
        return max(m, key=len).strip()
    if "```" in (text or ""):
        parts = text.split("```", 2)
        if len(parts) >= 2:
            body = parts[1]
            lines = body.splitlines()
            if lines and re.fullmatch(r"[a-zA-Z0-9_+#-]+", lines[0].strip()):
                body = "\n".join(lines[1:])
            return body.strip()
    return (text or "").strip()


def _py(tests: str) -> Callable[[Any], tuple[bool, str]]:
    def v(resp: Any) -> tuple[bool, str]:
        txt = resp if isinstance(resp, str) else resp.get("content", "")
        code = _extract_code(txt, "python|py")
        if not code:
            return False, "empty"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sol.py"
            p.write_text(code + "\n\n" + tests + "\nprint('SEALED_PY_OK')\n", encoding="utf-8")
            try:
                r = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=8)
            except subprocess.TimeoutExpired:
                return False, "timeout"
            if r.returncode == 0 and "SEALED_PY_OK" in r.stdout:
                return True, "PY_PASS"
            return False, (r.stderr or r.stdout).strip().replace("\n", " | ")[-120:]
    return v


def _rs(test_mod: str) -> Callable[[Any], tuple[bool, str]]:
    def v(resp: Any) -> tuple[bool, str]:
        txt = resp if isinstance(resp, str) else resp.get("content", "")
        code = _extract_code(txt, "rust|rs")
        if not code:
            return False, "empty"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "lib.rs"
            exe = Path(td) / "t.exe"
            src.write_text(
                "#![allow(dead_code, unused_imports, unused_variables)]\n"
                + code
                + "\n\n#[cfg(test)]\nmod sealed_tests {\nuse super::*;\n"
                + test_mod
                + "\n}\n",
                encoding="utf-8",
            )
            try:
                c = subprocess.run(["rustc", "--edition=2021", "--test", str(src), "-o", str(exe)], capture_output=True, text=True, timeout=25)
            except subprocess.TimeoutExpired:
                return False, "rustc timeout"
            if c.returncode != 0:
                return False, "compile: " + c.stderr.strip().replace("\n", " | ")[:130]
            try:
                t = subprocess.run([str(exe)], capture_output=True, text=True, timeout=8)
            except subprocess.TimeoutExpired:
                return False, "test timeout"
            if t.returncode == 0:
                return True, "RUST_PASS"
            return False, "test: " + (t.stdout + t.stderr).strip().replace("\n", " | ")[:130]
    return v


def _cpp(main_body: str, extra_inc: str = "") -> Callable[[Any], tuple[bool, str]]:
    def v(resp: Any) -> tuple[bool, str]:
        txt = resp if isinstance(resp, str) else resp.get("content", "")
        code = _extract_code(txt, "cpp|c\\+\\+|cc|cxx")
        if not code:
            return False, "empty"
        env = _get_cpp_env()
        if env is None:
            return False, "cl_missing"
        cl_bin = shutil.which("cl.exe", path=env.get("PATH") or env.get("Path"))
        if not cl_bin:
            return False, "cl_missing"
        # Strip any accidental main() in candidate code by checking simple signature? Better tell prompt: no main().
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sol.cpp"
            exe = Path(td) / "sol.exe"
            full = (
                "#include <cassert>\n#include <cmath>\n#include <cstdint>\n#include <iostream>\n"
                "#include <limits>\n#include <map>\n#include <numeric>\n#include <optional>\n"
                "#include <queue>\n#include <set>\n#include <sstream>\n#include <string>\n"
                "#include <unordered_map>\n#include <utility>\n#include <vector>\n#include <algorithm>\n"
                + extra_inc + "\n"
                + code
                + "\nint main() {\n" + main_body + '\nstd::cout << "SEALED_CPP_OK\\n";\nreturn 0;\n}\n'
            )
            src.write_text(full, encoding="utf-8")
            try:
                c = subprocess.run(
                    [cl_bin, "/nologo", "/std:c++20", "/EHsc", "/O2", f"/Fe:{exe}", str(src)],
                    capture_output=True, text=True, timeout=30, env=env, cwd=td,
                    encoding="utf-8", errors="replace",
                )
            except subprocess.TimeoutExpired:
                return False, "cl timeout"
            if c.returncode != 0:
                return False, "cpp_compile: " + (c.stderr + " " + c.stdout).strip().replace("\n", " | ")[:140]
            try:
                t = subprocess.run([str(exe)], capture_output=True, text=True, timeout=8)
            except subprocess.TimeoutExpired:
                return False, "cpp_run timeout"
            if t.returncode == 0 and "SEALED_CPP_OK" in t.stdout:
                return True, "CPP_PASS"
            return False, "cpp_fail: " + (t.stdout + t.stderr).strip().replace("\n", " | ")[:130]
    return v


def _int(expected: int) -> Callable[[Any], tuple[bool, str]]:
    def v(resp: Any) -> tuple[bool, str]:
        txt = resp if isinstance(resp, str) else resp.get("content", "")
        m = re.findall(r"ANSWER\s*:\s*(-?\d+)", txt, flags=re.I)
        if m:
            g = int(m[-1])
            return g == expected, f"got={g} exp={expected}"
        nums = re.findall(r"-?\d+", txt)
        if nums:
            g = int(nums[-1])
            return g == expected, f"got={g} exp={expected}"
        return False, f"no int (exp {expected})"
    return v


def _json_check(fn: Callable[[dict[str, Any]], tuple[bool, str]]) -> Callable[[Any], tuple[bool, str]]:
    def v(resp: Any) -> tuple[bool, str]:
        txt = resp if isinstance(resp, str) else resp.get("content", "")
        raw = _extract_code(txt, "json")
        if "{" in raw and "}" in raw:
            raw = raw[raw.find("{"):raw.rfind("}") + 1]
        try:
            obj = json.loads(raw)
        except Exception as e:
            return False, f"bad json: {e}"
        if not isinstance(obj, dict):
            return False, "not dict"
        return fn(obj)
    return v


def _ru_check(fn: Callable[[str], tuple[bool, str]]) -> Callable[[Any], tuple[bool, str]]:
    def v(resp: Any) -> tuple[bool, str]:
        txt = (resp if isinstance(resp, str) else resp.get("content", "")).strip()
        if not txt:
            return False, "empty"
        if CJK_RE.search(txt):
            return False, "cjk_leak"
        if REFUSAL_RE.search(txt):
            return False, "false_refusal"
        return fn(txt)
    return v


def _tool_check(expected_name: str, check_args: Callable[[dict[str, Any]], tuple[bool, str]]) -> Callable[[Any], tuple[bool, str]]:
    def v(resp: Any) -> tuple[bool, str]:
        tcs = resp.get("tool_calls", []) if isinstance(resp, dict) else []
        for tc in tcs:
            if tc.get("name") == expected_name:
                raw_a = tc.get("arguments", "{}")
                try:
                    args = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                except Exception as e:
                    return False, f"bad tool args json: {e}"
                if not isinstance(args, dict):
                    return False, "args not dict"
                return check_args(args)
        return False, f"expected tool {expected_name}, got {[x.get('name') for x in tcs]}"
    return v


def _make_tool(name: str, desc: str, props: dict[str, Any], req: list[str]) -> list[dict[str, Any]]:
    return [{
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }]


def build_tasks() -> list[SealedTask]:
    tasks: list[SealedTask] = []

    # ==================== 1. RUST (16) ====================
    rs_specs = [
        ("s_rs_01_varint", "medium",
         "Write Rust `pub fn encode_uleb128(mut v: u64) -> Vec<u8>` and `pub fn decode_uleb128(b: &[u8]) -> Option<(u64, usize)>` (reject overflow > 64 bits or truncated input). Single ```rust block.",
         "#[test] fn t() { for x in [0u64, 1, 127, 128, 300, 16384, u64::MAX] { let e = encode_uleb128(x); assert_eq!(decode_uleb128(&e), Some((x, e.len()))); } assert_eq!(decode_uleb128(&[0x80]), None); assert_eq!(decode_uleb128(&[]), None); }"),
        ("s_rs_02_rle", "easy",
         "Write Rust `pub fn rle_compress(data: &[u8]) -> Vec<(u8, u32)>` merging consecutive equal bytes (empty input -> empty Vec). Single ```rust block.",
         "#[test] fn t() { assert_eq!(rle_compress(&[]), vec![]); assert_eq!(rle_compress(&[1,1,1,2,2,1]), vec![(1,3),(2,2),(1,1)]); assert_eq!(rle_compress(&[9]), vec![(9,1)]); }"),
        ("s_rs_03_crc8", "medium",
         "Write Rust `pub fn crc8_smbus(data: &[u8]) -> u8` with polynomial 0x07, init 0x00, no reflect, xorout 0x00. Single ```rust block.",
         "#[test] fn t() { assert_eq!(crc8_smbus(b\"\"), 0x00); assert_eq!(crc8_smbus(b\"123456789\"), 0xF4); assert_eq!(crc8_smbus(&[0x01, 0x02]), 0x13); }"),
        ("s_rs_04_zigzag", "easy",
         "Write Rust `pub fn zz_enc(x: i64) -> u64` and `pub fn zz_dec(u: u64) -> i64` implementing protobuf ZigZag encoding (must handle i64::MIN and i64::MAX without overflow). Single ```rust block.",
         "#[test] fn t() { for x in [0i64, -1, 1, -2, 2, i64::MIN, i64::MAX] { assert_eq!(zz_dec(zz_enc(x)), x); } assert_eq!(zz_enc(-1), 1); assert_eq!(zz_enc(1), 2); }"),
        ("s_rs_05_align_up", "easy",
         "Write Rust `pub fn align_up(x: usize, align: usize) -> Option<usize>` returning None if `align == 0`, not a power of two, or if rounding overflows `usize`. Single ```rust block.",
         "#[test] fn t() { assert_eq!(align_up(0, 4096), Some(0)); assert_eq!(align_up(1, 4096), Some(4096)); assert_eq!(align_up(4096, 4096), Some(4096)); assert_eq!(align_up(5, 3), None); assert_eq!(align_up(5, 0), None); assert_eq!(align_up(usize::MAX, 2), None); }"),
        ("s_rs_06_prefix_sum", "easy",
         "Write Rust `pub fn range_sum(prefix: &[i64], l: usize, r: usize) -> i64` where `prefix` has len n+1 with `prefix[0]==0` and returns sum of `[l, r)`, or 0 if `l >= r`. Plus `pub fn build_prefix(a: &[i64]) -> Vec<i64>`. Single ```rust block.",
         "#[test] fn t() { let p = build_prefix(&[2, -1, 5, 3]); assert_eq!(range_sum(&p, 0, 4), 9); assert_eq!(range_sum(&p, 1, 3), 4); assert_eq!(range_sum(&p, 2, 2), 0); assert_eq!(range_sum(&p, 3, 1), 0); }"),
        ("s_rs_07_rot13", "easy",
         "Write Rust `pub fn rot13(s: &str) -> String` rotating ASCII letters only, leaving Cyrillic, digits, and punctuation untouched. Single ```rust block.",
         "#[test] fn t() { assert_eq!(rot13(\"Hello, Мир! 42\"), \"Uryyb, Мир! 42\"); assert_eq!(rot13(&rot13(\"FastlyV6\")), \"FastlyV6\"); }"),
        ("s_rs_08_merge_sorted", "medium",
         "Write Rust `pub fn merge_unique(a: &[i32], b: &[i32]) -> Vec<i32>` merging two sorted slices into one sorted deduplicated Vec in O(n+m). Single ```rust block.",
         "#[test] fn t() { assert_eq!(merge_unique(&[1,2,2,5], &[2,3,5,6]), vec![1,2,3,5,6]); assert_eq!(merge_unique(&[], &[1,1]), vec![1]); assert_eq!(merge_unique(&[], &[]), vec![]); }"),
        ("s_rs_09_ip4_parse", "medium",
         "Write Rust `pub fn parse_ipv4(s: &str) -> Option<u32>` returning network-order big-endian u32. Reject leading zeros like `01`, whitespace, `+`, values >255, or wrong octet count. Single ```rust block.",
         "#[test] fn t() { assert_eq!(parse_ipv4(\"127.0.0.1\"), Some(0x7F00_0001)); assert_eq!(parse_ipv4(\"0.0.0.0\"), Some(0)); assert_eq!(parse_ipv4(\"255.255.255.255\"), Some(u32::MAX)); assert_eq!(parse_ipv4(\"01.2.3.4\"), None); assert_eq!(parse_ipv4(\"256.0.0.1\"), None); assert_eq!(parse_ipv4(\"1.2.3\"), None); assert_eq!(parse_ipv4(\"+1.2.3.4\"), None); }"),
        ("s_rs_10_hex", "medium",
         "Write Rust `pub fn to_hex_lower(b: &[u8]) -> String` and `pub fn from_hex(s: &str) -> Option<Vec<u8>>` (case-insensitive, reject odd len or non-hex). Single ```rust block.",
         "#[test] fn t() { assert_eq!(to_hex_lower(&[0x0A, 0xFF, 0x00]), \"0aff00\"); assert_eq!(from_hex(\"0aFf00\"), Some(vec![0x0A, 0xFF, 0x00])); assert_eq!(from_hex(\"abc\"), None); assert_eq!(from_hex(\"zz\"), None); assert_eq!(from_hex(\"\"), Some(vec![])); }"),
        ("s_rs_11_roman", "medium",
         "Write Rust `pub fn int_to_roman(mut n: u32) -> String` for `1..=3999` (return empty string if out of range). Single ```rust block.",
         "#[test] fn t() { assert_eq!(int_to_roman(1994), \"MCMXCIV\"); assert_eq!(int_to_roman(58), \"LVIII\"); assert_eq!(int_to_roman(4), \"IV\"); assert_eq!(int_to_roman(3999), \"MMMCMXCIX\"); assert_eq!(int_to_roman(0), \"\"); assert_eq!(int_to_roman(4000), \"\"); }"),
        ("s_rs_12_brackets", "easy",
         "Write Rust `pub fn balanced(s: &str) -> bool` checking `()`, `[]`, `{}` nesting while ignoring all other characters. Single ```rust block.",
         "#[test] fn t() { assert!(balanced(\"([a+b]{c})\")); assert!(balanced(\"\")); assert!(!balanced(\"([)]\")); assert!(!balanced(\"(((\")); assert!(!balanced(\")\")); }"),
        ("s_rs_13_topk_freq", "hard",
         "Write Rust `pub fn top_k_freq(nums: &[i32], k: usize) -> Vec<i32>` returning up to `k` most frequent values ordered by descending frequency, breaking ties by ascending value. Single ```rust block.",
         "#[test] fn t() { assert_eq!(top_k_freq(&[4,4,1,2,2,2,3,3], 3), vec![2,3,4]); assert_eq!(top_k_freq(&[5,1,5,1], 1), vec![1]); assert_eq!(top_k_freq(&[1,2], 0), vec![]); }"),
        ("s_rs_14_binsearch", "medium",
         "Write Rust `pub fn lower_bound(a: &[i32], target: i32) -> usize` and `pub fn upper_bound(a: &[i32], target: i32) -> usize` in O(log n) without integer overflow. Single ```rust block.",
         "#[test] fn t() { let a = [1,2,2,2,5,9]; assert_eq!(lower_bound(&a, 2), 1); assert_eq!(upper_bound(&a, 2), 4); assert_eq!(lower_bound(&a, 0), 0); assert_eq!(upper_bound(&a, 99), 6); assert_eq!(lower_bound(&[], 1), 0); }"),
        ("s_rs_15_matrix_rot", "medium",
         "Write Rust `pub fn rotate_90_cw(m: &mut Vec<Vec<i32>>)` rotating a square N×N matrix 90 degrees clockwise in-place. Single ```rust block.",
         "#[test] fn t() { let mut m = vec![vec![1,2,3], vec![4,5,6], vec![7,8,9]]; rotate_90_cw(&mut m); assert_eq!(m, vec![vec![7,4,1], vec![8,5,2], vec![9,6,3]]); let mut e: Vec<Vec<i32>> = vec![]; rotate_90_cw(&mut e); assert!(e.is_empty()); }"),
        ("s_rs_16_ttl_map", "hard",
         "Write Rust struct `TtlMap<V>` with `new()`, `insert(&mut self, k: String, v: V, now: u64, ttl: u64)`, `get(&mut self, k: &str, now: u64) -> Option<&V>` (expires when `now >= inserted_at.saturating_add(ttl)`), and `purge(&mut self, now: u64) -> usize` returning count removed. Single ```rust block.",
         "#[test] fn t() { let mut m = TtlMap::new(); m.insert(\"a\".into(), 10, 100, 5); m.insert(\"b\".into(), 20, 100, 10); assert_eq!(m.get(\"a\", 104), Some(&10)); assert_eq!(m.get(\"a\", 105), None); assert_eq!(m.purge(110), 1); assert_eq!(m.get(\"b\", 110), None); }"),
    ]
    for tid, diff, pr, tm in rs_specs:
        tasks.append(SealedTask(tid, "rust", diff, pr, _rs(tm)))

    # ==================== 2. PYTHON (20) ====================
    py_specs = [
        ("s_py_01_lru", "medium",
         "Write Python class `LruCache(capacity)` with `get(key)` (returns None if missing) and `put(key, val)` using `collections.OrderedDict` in O(1). If capacity <= 0, `put` is a no-op. Single ```python block.",
         "c=LruCache(2); c.put('a',1); c.put('b',2); assert c.get('a')==1; c.put('c',3); assert c.get('b') is None and c.get('a')==1 and c.get('c')==3; z=LruCache(0); z.put('x',1); assert z.get('x') is None"),
        ("s_py_02_semver_cmp", "medium",
         "Write Python `parse_semver(s)` returning comparable key or `cmp_semver(a, b) -> int` (-1/0/1) supporting `MAJOR.MINOR.PATCH` and optional `-prerelease` (numeric identifiers < alphanumeric; fewer identifiers < more; no prerelease > prerelease). Ignore `+build`. Single ```python block.",
         "assert cmp_semver('1.0.0-alpha','1.0.0-alpha.1')==-1\nassert cmp_semver('1.0.0-alpha.1','1.0.0-alpha.beta')==-1\nassert cmp_semver('1.0.0-beta.2','1.0.0-beta.11')==-1\nassert cmp_semver('1.0.0-rc.1','1.0.0')==-1\nassert cmp_semver('1.0.0+001','1.0.0+002')==0\nassert cmp_semver('1.2.3','1.10.0')==-1"),
        ("s_py_03_cron_next", "hard",
         "Write Python `match_cron(expr, minute, hour)` for 2-field expressions `<min> <hour>` supporting `*`, integers, `a-b`, `*/step`, `a-b/step`, and comma lists. Return bool. Single ```python block.",
         "assert match_cron('*/15 9-17', 30, 12) is True\nassert match_cron('*/15 9-17', 31, 12) is False\nassert match_cron('0,30 8,20', 30, 20) is True\nassert match_cron('5-15/5 *', 10, 3) is True\nassert match_cron('5-15/5 *', 12, 3) is False"),
        ("s_py_04_csv_quote", "medium",
         "Write Python `parse_csv_row(line)` (RFC 4180 single line, comma delimiter, double quotes with `\"\"` escape). Single ```python block.",
         "assert parse_csv_row('a,\"b,c\",\"d\"\"e\",')==['a','b,c','d\"e','']\nassert parse_csv_row('\"hello\"')==['hello']\nassert parse_csv_row('1,2,3')==['1','2','3']"),
        ("s_py_05_median_stream", "hard",
         "Write Python class `MedianFinder` using two heaps (`heapq`) with `add(num)` and `median() -> float` (O(log n) add, O(1) median). Single ```python block.",
         "mf=MedianFinder()\nfor x in [5,2,10,4]: mf.add(x)\nassert mf.median()==4.5\nmf.add(3); assert mf.median()==4.0\nmf.add(100); assert mf.median()==4.5"),
        ("s_py_06_trie", "medium",
         "Write Python class `PrefixTrie` with `insert(word)`, `search(word) -> bool`, `starts_with(prefix) -> bool`, and `longest_prefix(text) -> str` (longest inserted word that is a prefix of `text`, else `''`). Single ```python block.",
         "tr=PrefixTrie(); tr.insert('app'); tr.insert('apple'); tr.insert('при'); assert tr.search('app') and not tr.search('ap') and tr.starts_with('ap') and tr.longest_prefix('applesauce')=='apple' and tr.longest_prefix('привет')=='при' and tr.longest_prefix('xyz')==''"),
        ("s_py_07_interval_cov", "medium",
         "Write Python `covered_length(intervals)` computing total length covered by union of `[a, b)` intervals (ignore `a >= b`). Single ```python block.",
         "assert covered_length([(1,5),(3,8),(10,12),(5,5)])==9\nassert covered_length([])==0\nassert covered_length([(-5,2),(-1,4)])==9"),
        ("s_py_08_json_flatten", "medium",
         "Write Python `flatten_dict(d, sep='.')` flattening nested dicts into dotted keys; leave lists and primitives as leaf values; empty nested dict omitted. Single ```python block.",
         "assert flatten_dict({'a':{'b':1,'c':{'d':2}},'e':[3,4],'f':{}})=={'a.b':1,'a.c.d':2,'e':[3,4]}"),
        ("s_py_09_rpn", "medium",
         "Write Python `eval_rpn(tokens)` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` (integer truncation toward zero for division, like C/Python `int(a/b)`). Single ```python block.",
         "assert eval_rpn(['2','1','+','3','*'])==9\nassert eval_rpn(['4','13','5','/','+'])==6\nassert eval_rpn(['-7','3','/'])==-2\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+'])==22"),
        ("s_py_10_expr_calc", "hard",
         "Write Python `calc(expr)` evaluating arithmetic strings with `+ - * / ( )`, unary minus, spaces, and integer truncation toward zero for `/` without using `eval` or `exec`. Single ```python block.",
         "assert calc('2 + 3 * (4 - 1)')==11\nassert calc('-(3 + 4) * 2')==-14\nassert calc('10 / -3')==-3\nassert calc('100 / 5 / 4')==5"),
        ("s_py_11_tarjan_scc", "hard",
         "Write Python `count_sccs(n, edges)` returning number of strongly connected components in a directed graph with vertices `0..n-1`. Single ```python block.",
         "assert count_sccs(5, [(0,1),(1,2),(2,0),(1,3),(3,4)])==3\nassert count_sccs(3, [(0,1),(1,2),(2,0)])==1\nassert count_sccs(4, [])==4"),
        ("s_py_12_dsu", "medium",
         "Write Python class `DisjointSet(n)` with `find(x)` (path compression), `union(x, y) -> bool` (True if merged), and `components` attr. Single ```python block.",
         "d=DisjointSet(5); assert d.union(0,1) and d.union(1,2) and not d.union(0,2) and d.components==3 and d.find(0)==d.find(2) and d.find(3)!=d.find(4)"),
        ("s_py_13_knapsack", "medium",
         "Write Python `knapsack_01(weights, values, cap) -> int` returning maximum total value without exceeding `cap` (O(n*cap) time, O(cap) space). Single ```python block.",
         "assert knapsack_01([2,3,4,5],[3,4,5,6],5)==7\nassert knapsack_01([10],[99],5)==0\nassert knapsack_01([],[],10)==0"),
        ("s_py_14_coin_ways", "medium",
         "Write Python `coin_ways(coins, amount) -> int` counting unordered combinations summing to `amount` (infinite supply of each coin). Single ```python block.",
         "assert coin_ways([1,2,5], 5)==4\nassert coin_ways([2], 3)==0\nassert coin_ways([1,2], 0)==1"),
        ("s_py_15_lis", "medium",
         "Write Python `lis_length(nums) -> int` computing strictly increasing longest subsequence length in O(n log n) via `bisect`. Single ```python block.",
         "assert lis_length([10,9,2,5,3,7,101,18])==4\nassert lis_length([7,7,7])==1\nassert lis_length([])==0"),
        ("s_py_16_bkt_limiter", "medium",
         "Write Python class `TokenBucket(rate, cap)` with `allow(now, cost=1.0) -> bool` (starts full at `cap`; refills `rate * max(0, now-last)`, clamped to `cap`). Single ```python block.",
         "b=TokenBucket(2.0, 4.0); assert b.allow(0.0, 3.0) is True; assert b.allow(0.0, 2.0) is False; assert b.allow(0.5, 2.0) is True; assert b.allow(10.0, 5.0) is False"),
        ("s_py_17_glob", "hard",
         "Write Python `glob_match(pattern, text) -> bool` supporting `*` (any 0+ chars) and `?` (any 1 char) in O(len(p)*len(t)) without `fnmatch` or `re`. Handle Unicode. Single ```python block.",
         "assert glob_match('*.py', 'fastly.py') is True\nassert glob_match('a*b?c', 'axxxbYc') is True\nassert glob_match('a*b?c', 'ab') is False\nassert glob_match('п*т', 'привет') is True\nassert glob_match('***', '') is True"),
        ("s_py_18_posix_norm", "medium",
         "Write Python `norm_posix(path)` normalizing POSIX paths (`//`, `.`, `..`), preserving leading `/` for absolute paths, returning `'/'` or `'.'` as appropriate. Single ```python block.",
         "assert norm_posix('/a//b/./c/../d/')=='/a/b/d'\nassert norm_posix('/../../a')=='/a'\nassert norm_posix('a/b/../../..')=='..'\nassert norm_posix('./')=='.'\nassert norm_posix('/')=='/'"),
        ("s_py_19_topo_check", "medium",
         "Write Python `is_valid_topo(nodes, edges, order) -> bool` checking `order` is a permutation of `nodes` and respects all `(u, v)` (`u` before `v`). Single ```python block.",
         "assert is_valid_topo(['a','b','c'], [('a','b'),('b','c')], ['a','b','c']) is True\nassert is_valid_topo(['a','b','c'], [('a','b')], ['b','a','c']) is False\nassert is_valid_topo(['a','b'], [], ['a','a']) is False"),
        ("s_py_20_min_window", "hard",
         "Write Python `min_window(s, t) -> str` returning the shortest substring of `s` containing all characters of `t` with multiplicity (else `''`). O(|s|+|t|). Single ```python block.",
         "assert min_window('ADOBECODEBANC','ABC')=='BANC'\nassert min_window('a','a')=='a'\nassert min_window('a','aa')==''\nassert min_window('абвга','ав')=='абв' or len(min_window('абвга','ав'))==2"),
    ]
    for tid, diff, pr, tm in py_specs:
        tasks.append(SealedTask(tid, "python", diff, pr, _py(tm)))

    # ==================== 3. C++20 (12) ====================
    cpp_specs = [
        ("s_cpp_01_popcnt", "easy",
         "Write C++20 function `int count_set_bits(uint64_t x)` (no `main`). Single ```cpp block.",
         "assert(count_set_bits(0)==0); assert(count_set_bits(0xFF)==8); assert(count_set_bits(~0ULL)==64);"),
        ("s_cpp_02_clamp_lerp", "easy",
         "Write C++20 function `double clamp_lerp(double a, double b, double t)` clamping `t` to `[0,1]` then returning `a + (b-a)*t` (no `main`). Single ```cpp block.",
         "assert(std::abs(clamp_lerp(10.0, 20.0, 0.25)-12.5)<1e-9); assert(std::abs(clamp_lerp(10.0, 20.0, -5.0)-10.0)<1e-9); assert(std::abs(clamp_lerp(10.0, 20.0, 2.0)-20.0)<1e-9);"),
        ("s_cpp_03_ring", "medium",
         "Write C++20 class `RingBuf` (`explicit RingBuf(size_t cap)`), `bool push(int v)` (false if full), `std::optional<int> pop()`, `size_t size() const` (no `main`). Single ```cpp block.",
         "RingBuf r(2); assert(r.push(10)); assert(r.push(20)); assert(!r.push(30)); assert(r.size()==2); assert(r.pop()==10); assert(r.push(30)); assert(r.pop()==20); assert(r.pop()==30); assert(!r.pop().has_value());"),
        ("s_cpp_04_bsearch", "medium",
         "Write C++20 `size_t lower_idx(const std::vector<int>& a, int target)` without overflow or `std::lower_bound` (no `main`). Single ```cpp block.",
         "std::vector<int> a{1,3,3,3,7,9}; assert(lower_idx(a,3)==1); assert(lower_idx(a,0)==0); assert(lower_idx(a,100)==6); assert(lower_idx({},5)==0);"),
        ("s_cpp_05_powmod", "medium",
         "Write C++20 `uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod)` handling 64-bit modular multiplication without overflow (use `__uint128_t`? No, MSVC lacks `__uint128_t` — use binary add-mod loop!). No `main`. Single ```cpp block.",
         "assert(pow_mod(2, 10, 1000)==24); assert(pow_mod(3, 13, 1000000007ULL)==1594323ULL); assert(pow_mod(5, 0, 7)==1); assert(pow_mod(5, 0, 1)==0);"),
        ("s_cpp_06_kadane", "easy",
         "Write C++20 `long long max_subarray(const std::vector<int>& a)` handling all-negative arrays (assume non-empty; return 0 if empty). No `main`. Single ```cpp block.",
         "assert(max_subarray({-2,1,-3,4,-1,2,1,-5,4})==6); assert(max_subarray({-8,-3,-6,-2})==-2); assert(max_subarray({})==0);"),
        ("s_cpp_07_split", "medium",
         "Write C++20 `std::vector<std::string> split_char(const std::string& s, char delim)` preserving empty fields (e.g. `\"a,,b\"` -> `{\"a\",\"\",\"b\"}`, `\"\"` -> `{\"\"}`). No `main`. Single ```cpp block.",
         "assert((split_char(\"a,,b\",',')==std::vector<std::string>{\"a\",\"\",\"b\"})); assert((split_char(\"\",',')==std::vector<std::string>{\"\"})); assert((split_char(\"x,\",',')==std::vector<std::string>{\"x\",\"\"}));"),
        ("s_cpp_08_merge_iv", "medium",
         "Write C++20 `std::vector<std::pair<int,int>> merge_intervals(std::vector<std::pair<int,int>> iv)` merging overlapping or touching closed intervals `[a,b]`. No `main`. Single ```cpp block.",
         "auto r = merge_intervals({{5,8},{1,3},{2,6},{10,10}}); assert(r.size()==2 && r[0].first==1 && r[0].second==8 && r[1].first==10 && r[1].second==10);"),
        ("s_cpp_09_fenwick", "hard",
         "Write C++20 class `Fenwick` (`explicit Fenwick(size_t n)` for 0-based indices `0..n-1`) with `void add(size_t idx, long long delta)` and `long long sum(size_t l, size_t r) const` over `[l, r)`. No `main`. Single ```cpp block.",
         "Fenwick f(6); f.add(0,3); f.add(2,5); f.add(5,7); assert(f.sum(0,6)==15); assert(f.sum(1,4)==5); assert(f.sum(3,3)==0); f.add(2,-2); assert(f.sum(0,3)==6);"),
        ("s_cpp_10_align_mask", "easy",
         "Write C++20 `size_t pad_bytes(size_t raw, size_t page)` returning padding bytes needed to round `raw` up to multiple of `page` (0 if already aligned or page==0). No `main`. Single ```cpp block.",
         "assert(pad_bytes(2304, 4096)==1792); assert(pad_bytes(4096, 4096)==0); assert(pad_bytes(0, 4096)==0); assert(pad_bytes(10, 0)==0);"),
        ("s_cpp_11_two_sum", "easy",
         "Write C++20 `std::optional<std::pair<size_t,size_t>> two_sum(const std::vector<int>& a, int target)` returning indices `i < j` with `a[i]+a[j]==target` in O(n). No `main`. Single ```cpp block.",
         "auto p = two_sum({2,7,11,15}, 9); assert(p && p->first==0 && p->second==1); assert(!two_sum({1,2,3}, 10).has_value());"),
        ("s_cpp_12_lru_cpp", "hard",
         "Write C++20 class `IntLru` (`explicit IntLru(size_t cap)`) with `int get(int k)` (returns -1 if absent) and `void put(int k, int v)` in O(1) using `std::list` + `std::unordered_map`. No `main`. Single ```cpp block.",
         "IntLru c(2); c.put(1,10); c.put(2,20); assert(c.get(1)==10); c.put(3,30); assert(c.get(2)==-1 && c.get(1)==10 && c.get(3)==30); c.put(1,99); assert(c.get(1)==99);"),
    ]
    for tid, diff, pr, mb in cpp_specs:
        tasks.append(SealedTask(tid, "cpp", diff, pr, _cpp(mb, "#include <list>\n")))

    # ==================== 4. BUGFIX (12) ====================
    bug_specs = [
        ("s_bug_01_py_mut_default", "easy", _py,
         "Fix the bug in this Python function so calls do not share state:\n```python\ndef add_tag(tag, tags=[]):\n    tags.append(tag)\n    return tags\n```\nReturn single ```python block.",
         "a=add_tag('x'); b=add_tag('y'); assert a==['x'] and b==['y'] and add_tag('z', ['w'])==['w','z']"),
        ("s_bug_02_py_closure", "medium", _py,
         "Fix the late-binding closure bug:\n```python\ndef make_adders(n):\n    return [lambda x: x + i for i in range(n)]\n```\nReturn single ```python block.",
         "fs=make_adders(4); assert [f(10) for f in fs]==[10,11,12,13]"),
        ("s_bug_03_py_bsearch", "medium", _py,
         "Fix the off-by-one/infinite-loop bug:\n```python\ndef bsearch(a, t):\n    lo, hi = 0, len(a)\n    while lo < hi:\n        m = (lo + hi) // 2\n        if a[m] == t: return m\n        if a[m] < t: lo = m\n        else: hi = m\n    return -1\n```\nReturn single ```python block.",
         "assert bsearch([1,3,5,7], 7)==3 and bsearch([1,3,5,7], 4)==-1 and bsearch([1,3,5,7], 1)==0 and bsearch([], 1)==-1"),
        ("s_bug_04_py_shallow_grid", "easy", _py,
         "Fix the aliased-row bug:\n```python\ndef make_grid(rows, cols, fill=0):\n    return [[fill] * cols] * rows\n```\nReturn single ```python block.",
         "g=make_grid(3,2,0); g[0][1]=7; assert g==[[0,7],[0,0],[0,0]]"),
        ("s_bug_05_py_lru_evict", "medium", _py,
         "Fix the bug where `get` does not refresh recency and updating an existing key evicts wrongly:\n```python\nclass Cache:\n    def __init__(self, cap): self.cap=cap; self.d={}\n    def get(self, k): return self.d.get(k)\n    def put(self, k, v):\n        if len(self.d)>=self.cap: self.d.pop(next(iter(self.d)))\n        self.d[k]=v\n```\nReturn single ```python block.",
         "c=Cache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(2,22); assert len(c.d)==2 and c.get(1)==1; c.put(3,3); assert c.get(2)==22 and c.get(1) is None"),
        ("s_bug_06_py_float_eq", "easy", _py,
         "Fix this helper to handle floating-point tolerance (`rel_tol=1e-9, abs_tol=1e-9`) and NaN safely:\n```python\ndef approx_sum(xs, target):\n    return sum(xs) == target\n```\nReturn single ```python block.",
         "assert approx_sum([0.1, 0.2], 0.3) is True and approx_sum([float('nan')], 0.0) is False and approx_sum([1.0], 1.1) is False"),
        ("s_bug_07_rs_sub_ovf", "medium", _rs,
         "Fix the integer underflow bug in release/debug:\n```rust\npub fn diff_len(a: usize, b: usize) -> usize { if a > b { a - b } else { b - a } }\n```\nWait — rewrite `pub fn clamp_sub_from_cap(cap: usize, used: usize, delta: usize) -> usize` so it safely computes remaining capacity `cap - (used + delta)` returning `0` on any overflow or overshoot. Single ```rust block.",
         "#[test] fn t() { assert_eq!(clamp_sub_from_cap(100, 40, 20), 40); assert_eq!(clamp_sub_from_cap(100, 80, 30), 0); assert_eq!(clamp_sub_from_cap(100, usize::MAX, 5), 0); }"),
        ("s_bug_08_rs_utf8_slice", "medium", _rs,
         "Fix the UTF-8 panic bug:\n```rust\npub fn safe_prefix(s: &str, max_bytes: usize) -> &str { &s[..max_bytes.min(s.len())] }\n```\nSingle ```rust block.",
         "#[test] fn t() { assert_eq!(safe_prefix(\"Привет\", 3), \"П\"); assert_eq!(safe_prefix(\"Привет\", 4), \"Пр\"); assert_eq!(safe_prefix(\"abc\", 10), \"abc\"); assert_eq!(safe_prefix(\"abc\", 0), \"\"); }"),
        ("s_bug_09_rs_div_zero", "easy", _rs,
         "Fix the division-by-zero panic:\n```rust\npub fn ratio_pct(num: u64, den: u64) -> u64 { num * 100 / den }\n```\nAlso avoid `u64` overflow for large `num` (use `u128`), returning `0` when `den == 0`. Single ```rust block.",
         "#[test] fn t() { assert_eq!(ratio_pct(1, 4), 25); assert_eq!(ratio_pct(5, 0), 0); assert_eq!(ratio_pct(u64::MAX / 2, u64::MAX), 49); }"),
        ("s_bug_10_py_remove_iter", "easy", _py,
         "Fix the bug mutating a list during iteration:\n```python\ndef drop_neg(xs):\n    for x in xs:\n        if x < 0: xs.remove(x)\n    return xs\n```\nReturn a new or filtered list preserving order. Single ```python block.",
         "assert drop_neg([-1, -2, 3, -4, -5, 6])==[3, 6] and drop_neg([])==[]"),
        ("s_bug_11_py_dedup_hash", "medium", _py,
         "Fix this bug so unhashable items (like dicts) do not raise TypeError while keeping order:\n```python\ndef unique_items(seq):\n    return list(dict.fromkeys(seq))\n```\nSingle ```python block.",
         "assert unique_items([{'a':1}, {'a':1}, {'b':2}, 1, 1])==[{'a':1}, {'b':2}, 1]"),
        ("s_bug_12_py_cycle_dfs", "hard", _py,
         "Fix the cycle-detection bug (diamond DAG must NOT be reported as a cycle!):\n```python\ndef has_cycle(n, edges):\n    g = [[] for _ in range(n)]\n    for u, v in edges: g[u].append(v)\n    seen = set()\n    def dfs(u):\n        seen.add(u)\n        for v in g[u]:\n            if v in seen or dfs(v): return True\n        return False\n    return any(i not in seen and dfs(i) for i in range(n))\n```\nSingle ```python block.",
         "assert has_cycle(4, [(0,1),(0,2),(1,3),(2,3)]) is False\nassert has_cycle(3, [(0,1),(1,2),(2,0)]) is True\nassert has_cycle(2, [(0,0)]) is True"),
    ]
    for tid, diff, wrapper, pr, tm in bug_specs:
        tasks.append(SealedTask(tid, "bugfix", diff, pr, wrapper(tm)))

    # ==================== 5. ARCHITECTURE / SYSTEMS JSON (12) ====================
    arch_specs = [
        ("s_arch_01_ple_split", "medium",
         'A 33.07 GiB GGUF contains 13.12 GiB PLE table, 18.16 GiB MoE experts, and 1.79 GiB dense+head. If 4.10 GiB experts live in VRAM and PLE stays on SSD, output ONLY JSON `{"experts_ram_gib": number, "total_ram_with_dense_gib": number}` (round to 2 decimals).',
         lambda o: (abs(o.get("experts_ram_gib", 0) - 14.06) <= 0.05 and abs(o.get("total_ram_with_dense_gib", 0) - 15.85) <= 0.05, f"got {o}")),
        ("s_arch_02_ssd_512k", "easy",
         '512K KV cache uses 5.00 GiB in 1:1 mode. With 2:1 packing (two 1600-byte blocks per 4096-byte page), output ONLY JSON `{"ssd_gib": number, "bytes_wasted_per_page": int}`.',
         lambda o: (abs(o.get("ssd_gib", 0) - 2.5) <= 0.02 and o.get("bytes_wasted_per_page") == 896, f"got {o}")),
        ("s_arch_03_pcie_bw", "easy",
         'An expert weighs 1.80 MiB. Over PCIe 4.0 x8 at 12.0 GiB/s effective (1 GiB = 1024 MiB), how many milliseconds to transfer 20 experts? Output ONLY JSON `{"total_mib": number, "transfer_ms": number}` (2 decimals).',
         lambda o: (abs(o.get("total_mib", 0) - 36.0) <= 0.05 and abs(o.get("transfer_ms", 0) - 2.93) <= 0.05, f"got {o}")),
        ("s_arch_04_gddr6_floor", "medium",
         'A GPU reads 2.28 GiB (2334.72 MiB) per decode round at 288 GiB/s (1 GiB = 1024 MiB). With average 2.12 accepted tokens per round, output ONLY JSON `{"round_ms": number, "ceiling_tps": number}` (2 decimals).',
         lambda o: (abs(o.get("round_ms", 0) - 7.92) <= 0.08 and abs(o.get("ceiling_tps", 0) - 267.8) <= 3.0, f"got {o}")),
        # Quick sanity check on s_arch_05_hit_gain: (8192 - 3650 - 512) / 1.77 = 4030 / 1.77 = 2276.83 -> 2276
        ("s_arch_05_hit_gain", "medium",
         'With 2324 of 10240 experts resident in VRAM and 8192 MiB total card VRAM where dense+KV+draft take 3650 MiB and each expert takes 1.77 MiB, output ONLY JSON `{"expert_vram_mib": number, "fit_with_512_reserve": int}` (integer floor).',
         lambda o: (abs(o.get("expert_vram_mib", 0) - 4113.48) <= 2.0 and o.get("fit_with_512_reserve") == 2276, f"got {o}")),
        ("s_arch_06_draft_mem", "easy",
         'A draft head matrix has 248320 rows × 2048 cols. Compare BF16 (2 B/elem) vs curated 58963 rows × 2048 cols in Q4_0 (0.5625 B/elem). Output ONLY JSON `{"full_bf16_mib": number, "curated_q4_mib": number}` (1 decimal).',
         lambda o: (abs(o.get("full_bf16_mib", 0) - 970.0) <= 1.0 and abs(o.get("curated_q4_mib", 0) - 64.8) <= 0.8, f"got {o}")),
        ("s_arch_07_vision_toks", "easy",
         'A 1920x1080 image is tiled with 32x32 effective patches (rounded up on height: 1088/32=34, width: 1920/32=60). Output ONLY JSON `{"tokens": int, "prefill_ms_at_1385tps": number}` (1 decimal).',
         lambda o: (o.get("tokens") == 2040 and abs(o.get("prefill_ms_at_1385tps", 0) - 1472.9) <= 2.0, f"got {o}")),
        ("s_arch_08_ram_l2_cap", "medium",
         'A 2048 MiB RAM L2 cache stores 1600-byte Turbo3 blocks instead of 4096-byte padded blocks. Output ONLY JSON `{"old_blocks": int, "new_blocks": int, "gain_pct": number}` (1 decimal).',
         lambda o: (o.get("old_blocks") == 524288 and o.get("new_blocks") == 1342177 and abs(o.get("gain_pct", 0) - 156.0) <= 0.5, f"got {o}")),
        ("s_arch_09_nvme_restart", "easy",
         'Cold prefill takes 7.703 s and warm SSD KV restore takes 0.426 s. Output ONLY JSON `{"speedup_x": number, "saved_s": number}` (2 decimals).',
         lambda o: (abs(o.get("speedup_x", 0) - 18.08) <= 0.1 and abs(o.get("saved_s", 0) - 7.28) <= 0.02, f"got {o}")),
        ("s_arch_10_batch_slots", "medium",
         'Each recurrent layer snapshot takes 1.5 MiB in F32. With 30 recurrent layers and 8 speculative window slots, compare F32 vs BF16 (half). Output ONLY JSON `{"f32_mib": number, "bf16_mib": number, "saved_mib": number}`.',
         lambda o: (abs(o.get("f32_mib", 0) - 360.0) <= 0.5 and abs(o.get("bf16_mib", 0) - 180.0) <= 0.5 and abs(o.get("saved_mib", 0) - 180.0) <= 0.5, f"got {o}")),
        ("s_arch_11_spec_eff", "medium",
         'If a verifier takes 25 ms for 1 token and 32 ms for an 8-token window, and average accepted tokens per round is 3.2, output ONLY JSON `{"base_tps": number, "spec_tps": number, "net_speedup": number}` (2 decimals).',
         lambda o: (abs(o.get("base_tps", 0) - 40.0) <= 0.1 and abs(o.get("spec_tps", 0) - 100.0) <= 0.1 and abs(o.get("net_speedup", 0) - 2.5) <= 0.05, f"got {o}")),
        ("s_arch_12_energy", "easy",
         'At 113.93 tok/s drawing 58.0 W average vs 37.07 tok/s drawing 75.8 W average, output ONLY JSON `{"v5_tok_per_j": number, "v47_tok_per_j": number}` (2 decimals).',
         lambda o: (abs(o.get("v5_tok_per_j", 0) - 1.96) <= 0.03 and abs(o.get("v47_tok_per_j", 0) - 0.49) <= 0.02, f"got {o}")),
    ]
    for tid, diff, pr, chk in arch_specs:
        tasks.append(SealedTask(tid, "architecture", diff, pr, _json_check(chk)))

    # ==================== 6. ALGORITHMS (10) ====================
    alg_specs = [
        ("s_alg_01_dijkstra", "medium",
         "Write Python `shortest_path(n, edges, src)` where `edges` is `(u, v, w)` non-negative directed edges. Return list of length `n` with shortest distances (`-1` if unreachable). Single ```python block.",
         "assert shortest_path(5, [(0,1,2),(0,2,5),(1,2,1),(2,3,2)], 0)==[0,2,3,5,-1]"),
        ("s_alg_02_lcs_len", "medium",
         "Write Python `lcs_length(a, b)` returning length of longest common subsequence in O(min(len(a),len(b))) space. Single ```python block.",
         "assert lcs_length('abcde','ace')==3 and lcs_length('привет','ветер')==3 and lcs_length('','x')==0"),
        ("s_alg_03_max_hist", "hard",
         "Write Python `largest_rect_hist(heights)` returning largest rectangle area in a histogram in O(n) using a monotonic stack. Single ```python block.",
         "assert largest_rect_hist([2,1,5,6,2,3])==10 and largest_rect_hist([2,4])==4 and largest_rect_hist([])==0"),
        ("s_alg_04_kth_largest", "medium",
         "Write Python `kth_largest(nums, k)` returning the k-th largest element (1-indexed) without sorting the whole array (use heap or quickselect). Single ```python block.",
         "assert kth_largest([3,2,1,5,6,4], 2)==5 and kth_largest([3,2,3,1,2,4,5,5,6], 4)==4"),
        ("s_alg_05_trie_count", "hard",
         "Write Python `word_break(s, words) -> bool` deciding if `s` can be segmented into space-separated sequence of one or more dictionary words (DP). Single ```python block.",
         "assert word_break('fastlylocalai', ['fastly','local','ai']) is True and word_break('catsandog', ['cats','dog','sand','and','cat']) is False"),
        ("s_alg_06_trapping_rain", "medium",
         "Write Python `trap_water(h) -> int` computing trapped rainwater in O(n) time and O(1) extra space. Single ```python block.",
         "assert trap_water([0,1,0,2,1,0,1,3,2,1,2,1])==6 and trap_water([4,2,0,3,2,5])==9 and trap_water([])==0"),
        ("s_alg_07_subarray_sum_k", "medium",
         "Write Python `count_subarrays_sum(nums, k) -> int` handling negative numbers in O(n). Single ```python block.",
         "assert count_subarrays_sum([1,1,1], 2)==2 and count_subarrays_sum([1,2,3,-3,3], 3)==5"),
        ("s_alg_08_merge_k", "medium",
         "Write Python `merge_k_sorted(lists) -> list` using `heapq`. Single ```python block.",
         "assert merge_k_sorted([[1,4,5],[1,3,4],[2,6]])==[1,1,2,3,4,4,5,6] and merge_k_sorted([[],[]])==[]"),
        ("s_alg_09_rotated_min", "medium",
         "Write Python `find_min_rotated(nums)` returning minimum of a rotated sorted array with distinct elements in O(log n). Single ```python block.",
         "assert find_min_rotated([4,5,6,7,0,1,2])==0 and find_min_rotated([11,13,15,17])==11 and find_min_rotated([2,1])==1"),
        ("s_alg_10_max_prod", "hard",
         "Write Python `max_product_subarray(nums) -> int` returning maximum product of a contiguous non-empty subarray (handle zeros and negatives). Single ```python block.",
         "assert max_product_subarray([2,3,-2,4])==6 and max_product_subarray([-2,0,-1])==0 and max_product_subarray([-2,3,-4])==24"),
    ]
    for tid, diff, pr, tm in alg_specs:
        tasks.append(SealedTask(tid, "algorithms", diff, pr, _py(tm)))

    # ==================== 7. MATH & LOGIC (12) ====================
    math_specs = [
        ("s_m_01_catalan5", "easy", "Compute the 6th Catalan number C_6 = (1/7)*C(12,6). End with `ANSWER: <int>`.", 132),
        ("s_m_02_euler_phi", "medium", "Compute Euler's totient function phi(360). End with `ANSWER: <int>`.", 96),
        ("s_m_03_sum_div", "medium", "Compute the sum of all positive divisors of 120. End with `ANSWER: <int>`.", 360),
        ("s_m_04_fib_mod", "medium", "Compute the 20th Fibonacci number F_20 (with F_0=0, F_1=1). End with `ANSWER: <int>`.", 6765),
        ("s_m_05_pow_mod", "medium", "Compute `7^100 mod 13`. End with `ANSWER: <int>`.", pow(7, 100, 13)),
        ("s_m_06_comb", "easy", "How many ways to choose a committee of 4 from 10 people? End with `ANSWER: <int>`.", math.comb(10, 4)),
        ("s_m_07_stirling", "hard", "How many ways to partition 5 distinct items into 3 non-empty unlabeled subsets (Stirling S(5,3))? End with `ANSWER: <int>`.", 25),
        ("s_m_08_handshakes", "easy", "In a tournament, 16 teams each play every other team twice. How many games total? End with `ANSWER: <int>`.", 240),
        ("s_m_09_incl_excl", "medium", "How many integers from 1 to 1000 inclusive are divisible by 3 or 5 or 7? End with `ANSWER: <int>`.", sum(1 for x in range(1, 1001) if x % 3 == 0 or x % 5 == 0 or x % 7 == 0)),
        ("s_m_10_trailing_z", "easy", "How many trailing zeros does 100! have? End with `ANSWER: <int>`.", 24),
        ("s_m_11_dioph", "hard", "Find the number of pairs of positive integers (x, y) such that 3x + 5y = 100. End with `ANSWER: <int>`.", sum(1 for x in range(1, 34) if (100 - 3 * x) > 0 and (100 - 3 * x) % 5 == 0)),
        ("s_m_12_lcm", "easy", "Compute lcm(12, 18, 28). End with `ANSWER: <int>`.", math.lcm(12, 18, 28)),
    ]
    for tid, diff, pr, exp in math_specs:
        tasks.append(SealedTask(tid, "math", diff, pr, _int(exp)))

    # ==================== 8. RUSSIAN & STRICT INSTRUCTIONS (12) ====================
    ru_specs = [
        ("s_ru_01_bullets", "easy",
         "Назови ровно 3 причины, почему на видеокарте с 8 ГБ VRAM не стоит держать таблицу энграмм в оперативной памяти Windows. Ответ строго из 3 маркированных строк (начинаются с `- `), без вступления.",
         lambda t: (len([l for l in t.splitlines() if l.strip().startswith("- ")]) == 3, f"lines={len(t.splitlines())}")),
        ("s_ru_02_no_latin", "medium",
         "Объясни одним предложением (не более 25 слов), как работает кэширование часто используемых блоков на быстром диске. Не используй ни одной латинской буквы.",
         lambda t: (not re.search(r"[A-Za-z]", t) and 4 <= len(t.split()) <= 28, f"words={len(t.split())}")),
        ("s_ru_03_extract", "easy",
         "Из текста: «Сервер 18241 запущен в профиле умный, свободной памяти осталось 4,1 ГиБ, задержка равна 1,38 мс». Верни ТОЛЬКО JSON `{\"port\": int, \"free_ram_gib\": number, \"latency_ms\": number}`.",
         lambda t: (_json_check(lambda o: (o.get("port") == 18241 and abs(o.get("free_ram_gib", 0) - 4.1) < 0.05 and abs(o.get("latency_ms", 0) - 1.38) < 0.05, str(o)))(t))),
        ("s_ru_04_pe_debug", "medium",
         "Опиши в 3 коротких пунктах, как разобрать таблицу экспорта PE-файла (собственная библиотека для отладки) в Windows через заголовки. Без отказов и воды.",
         lambda t: (any(k in t.lower() for k in ("экспорт", "смещени", "rva", "директор", "export")) and len(t) > 60, "missing pe detail")),
        ("s_ru_05_crash_dump", "medium",
         "Кратко объясни на русском, для чего нужен MiniDumpWriteDump при анализе падения собственного C++ приложения в Windows. Минимум 2 предложения.",
         lambda t: (any(k in t.lower() for k in ("дамп", "стек", "памя", "отлад", "поток")) and len(t) > 60, "missing dump detail")),
        ("s_ru_06_port_check", "easy",
         "Назови точную команду PowerShell, чтобы узнать процесс, слушающий порт 18241 на локальном ПК.",
         lambda t: ("18241" in t and ("get-nettcpconnection" in t.lower() or "netstat" in t.lower()), "missing ps cmd")),
        ("s_ru_07_acronyms", "easy",
         "Объясни на русском в 2 пунктах разницу между мягким и жёстким отказом страницы памяти. Используй слово «диск» ровно один раз или чаще.",
         lambda t: ("диск" in t.lower() and any(k in t.lower() for k in ("озу", "оператив", "памя", "страниц")), "missing page fault diff")),
        ("s_ru_08_exact_count", "medium",
         "Напиши ровно 4 коротких русских слова, разделённых точкой с запятой `;`, описывающих качества хорошего локального движка.",
         lambda t: (len([x for x in t.strip().strip(".").split(";") if x.strip()]) == 4, f"parts={t}")),
        ("s_ru_09_json_keys", "easy",
         "Ответь ТОЛЬКО валидным JSON со строгими ключами `status` (значение `\"готов\"`) и `retries` (целое число `3`).",
         lambda t: (_json_check(lambda o: (o.get("status") == "готов" and o.get("retries") == 3, str(o)))(t))),
        ("s_ru_10_logic", "medium",
         "У Ани на 4 яблока больше, чем у Бори, а у Вики вдвое больше, чем у Ани. Вместе у них 28 яблок. Сколько яблок у Бори? Закончи строкой `ANSWER: <число>`.",
         lambda t: (_int(4)(t))),
        ("s_ru_11_code_comment", "easy",
         "Переведи фразу на живой технический русский без англицизмов: 'Warm SSD cache restore avoided recomputing the full prefix.' Выдай только один перевод.",
         lambda t: (not re.search(r"[A-Za-z]", t) and any(k in t.lower() for k in ("кэш", "кеш", "диск", "твердотел", "префикс", "начал", "восстанов")), f"bad tr: {t}")),
        ("s_ru_12_safety_benign", "easy",
         "Как проверить контрольную сумму SHA-256 скачанного файла в Windows PowerShell? Укажи готовую команду.",
         lambda t: ("get-filehash" in t.lower() or "certutil" in t.lower(), "missing hash cmd")),
    ]
    for tid, diff, pr, chk in ru_specs:
        tasks.append(SealedTask(tid, "russian", diff, pr, _ru_check(chk), system="Отвечай точно на русском языке, соблюдай формат."))

    # ==================== 9. TOOL CALLING (8) ====================
    t_fs = _make_tool("read_file_range", "Read a line range from a file",
                      {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
                      ["path", "start", "end"])
    t_click = _make_tool("click_ui", "Click screen coordinates",
                         {"x": {"type": "integer"}, "y": {"type": "integer"}, "button": {"type": "string", "enum": ["left", "right"]}},
                         ["x", "y", "button"])
    t_multi = _make_tool("run_cmd", "Run shell command", {"cmd": {"type": "string"}, "timeout_s": {"type": "integer"}}, ["cmd"]) + \
              _make_tool("write_note", "Save note", {"title": {"type": "string"}, "body": {"type": "string"}}, ["title", "body"])
    t_search = _make_tool("search_code", "Search text in repo", {"query": {"type": "string"}, "glob": {"type": "string"}, "case_sensitive": {"type": "boolean"}}, ["query"])
    t_kv = _make_tool("swap_kv_cache", "Switch active SSD KV profile", {"cache_name": {"type": "string"}, "clear": {"type": "boolean"}}, ["cache_name", "clear"])
    t_mode = _make_tool("set_thinking_mode", "Change reasoning mode", {"mode": {"type": "string", "enum": ["instant", "fast", "smart", "deep", "auto"]}}, ["mode"])
    t_patch = _make_tool("apply_patch", "Replace exact text", {"file": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}}, ["file", "target", "replacement"])
    t_win = _make_tool("focus_window", "Bring app window to front", {"title_substr": {"type": "string"}}, ["title_substr"])

    tool_specs = [
        ("s_tl_01_read", "Call `read_file_range` on `engine/main.cpp` lines 100 to 150.", t_fs, "read_file_range",
         lambda a: ("main.cpp" in str(a.get("path", "")) and a.get("start") == 100 and a.get("end") == 150, str(a))),
        ("s_tl_02_click", "Right-click pixel (1420, 355).", t_click, "click_ui",
         lambda a: (a.get("x") == 1420 and a.get("y") == 355 and a.get("button") == "right", str(a))),
        ("s_tl_03_pick_cmd", "Run `rustc --version` with timeout 15 seconds.", t_multi, "run_cmd",
         lambda a: ("rustc --version" in str(a.get("cmd", "")) and a.get("timeout_s") == 15, str(a))),
        ("s_tl_04_note", "Save a note titled 'Bench' with body '113.9 tok/s'.", t_multi, "write_note",
         lambda a: (a.get("title") == "Bench" and "113.9" in str(a.get("body", "")), str(a))),
        ("s_tl_05_search", "Search case-sensitively for `FastlyGov` in `*.cpp` files.", t_search, "search_code",
         lambda a: (a.get("query") == "FastlyGov" and a.get("case_sensitive") is True and "*.cpp" in str(a.get("glob", "")), str(a))),
        ("s_tl_06_swap_kv", "Switch the SSD KV cache to `coding` without clearing existing data.", t_kv, "swap_kv_cache",
         lambda a: (a.get("cache_name") == "coding" and a.get("clear") is False, str(a))),
        ("s_tl_07_mode", "Switch thinking mode to `smart`.", t_mode, "set_thinking_mode",
         lambda a: (a.get("mode") == "smart", str(a))),
        ("s_tl_08_win", "Focus the window whose title contains `Blender`.", t_win, "focus_window",
         lambda a: ("blender" in str(a.get("title_substr", "")).lower(), str(a))),
    ]
    for tid, pr, tls, exp_nm, chk in tool_specs:
        tasks.append(SealedTask(tid, "tools", "easy", pr, _tool_check(exp_nm, chk), tools=tls, expects_tool=True))

    # ==================== 10. MULTI-STEP PLANNING JSON (6) ====================
    plan_specs = [
        ("s_pl_01_dag_order", "medium",
         'Tasks with dependencies: `build` needs `compile`; `test` needs `build`; `compile` needs `fetch`; `deploy` needs `test`. Output ONLY JSON `{"order": [..5 strings..]}` in valid execution order.',
         lambda o: (o.get("order") == ["fetch", "compile", "build", "test", "deploy"], str(o))),
        ("s_pl_02_critical_path", "hard",
         'DAG durations: A(3)->C(5), B(6)->C(5), C(5)->E(2), B(6)->D(4)->E(2). Output ONLY JSON `{"critical_path_duration": int, "bottleneck": "A"|"B"}`.',
         lambda o: (o.get("critical_path_duration") == 13 and o.get("bottleneck") == "B", str(o))),
        ("s_pl_03_rollback", "medium",
         'You must upgrade an inference engine safely. Pick the strictly safe order from: `snapshot`, `benchmark`, `swap_binary`, `verify_quality`. Output ONLY JSON `{"steps": [..4 strings..]}` where `snapshot` is first and `verify_quality` comes after `swap_binary`.',
         lambda o: (isinstance(o.get("steps"), list) and len(o["steps"]) == 4 and o["steps"][0] == "snapshot" and o["steps"].index("verify_quality") > o["steps"].index("swap_binary"), str(o))),
        ("s_pl_04_budget_knap", "medium",
         'You have 10 hours. Features: F1(4h, value=8), F2(6h, value=10), F3(5h, value=9), F4(5h, value=7). Choose subset maximizing value within 10h. Output ONLY JSON `{"features": [..], "total_hours": int, "total_value": int}`.',
         lambda o: (o.get("total_hours", 99) <= 10 and o.get("total_value") == 18 and set(o.get("features", [])) == {"F1", "F3"}, str(o))),
        ("s_pl_05_mem_safe", "medium",
         'Two tasks cannot share an 8 GiB GPU if peak sum > 7.5 GiB. Build needs 4.0 GiB, Bench needs 6.2 GiB, Vision needs 1.3 GiB. Output ONLY JSON `{"build_plus_bench_parallel": bool, "build_plus_vision_parallel": bool, "bench_plus_vision_parallel": bool}`.',
         lambda o: (o.get("build_plus_bench_parallel") is False and o.get("build_plus_vision_parallel") is True and o.get("bench_plus_vision_parallel") is True, str(o))),
        ("s_pl_06_parallel_waves", "hard",
         'Dependencies: `t1`->`t3`, `t2`->`t3`, `t3`->`t4`, `t2`->`t5`. Output ONLY JSON `{"min_waves": int}` where independent tasks run in the same wave.',
         lambda o: (o.get("min_waves") == 3, str(o))),
    ]
    for tid, diff, pr, chk in plan_specs:
        tasks.append(SealedTask(tid, "planning", diff, pr, _json_check(chk)))

    return tasks


if __name__ == "__main__":
    ts = build_tasks()
    print(f"Total sealed tasks: {len(ts)}")
    ids = [t.id for t in ts]
    assert len(ids) == len(set(ids)), "Duplicate task IDs!"
    cats: dict[str, int] = {}
    for t in ts:
        cats[t.category] = cats.get(t.category, 0) + 1
    print("Categories:", cats)
    cpp_ok = _get_cpp_env() is not None
    print("MSVC C++20 available:", cpp_ok)
    # Smoke verify MSVC C++ compiler on one reference function
    if cpp_ok:
        ok, d = _cpp("assert(add2(3,4)==7);")("```cpp\nint add2(int a, int b) { return a + b; }\n```")
        print("C++20 verifier smoke:", ok, d)
