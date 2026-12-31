# code_hash is not stable across Python versions

Status: research note, no code changed. Benchmark: `benchmarks/code_hash_cross_python.py`.

## Why it matters

`code_hash` (src/honestsweep/hashing.py) is `sha256(ast.dump(normalized_tree) + captured values)[:16]`.
It feeds two things:

- `cache_key = sha256(code_hash | data_hash | params)`. A new `code_hash` means every cached trial misses and is re-run.
- `n_trials_raw` in `Results.honest()` is the number of distinct `(code_hash, params)` pairs (results.py, `drop_duplicates(["code_hash", "params"])`; the CLI `status` line does the same). After an interpreter upgrade the same grid is counted twice, so N doubles and the deflated Sharpe gets harsher for no real reason. `n_trials_effective` comes from return correlation clustering and is less exposed, but the raw N is what is reported and is the fallback.

`ast.dump` is not a stable serialization format. It prints the node fields of whatever Python is running.

## What was tested

Interpreters found locally and used (each ran the script directly, no project dependencies; the stdlib-only script needs none):

| Interpreter | Source |
|---|---|
| 3.11.15 | uv-managed |
| 3.12.2 | conda base |
| 3.12.9 | conda env |
| 3.13.2 | python.org framework |
| 3.13.3 | Homebrew |

Not tested: **3.14**. No 3.14 interpreter exists on this machine (no uv binary, no pyenv versions, not in conda), and installing one needs network access that this task did not use. The 3.14 section below is reasoning from the CPython changelog, not measurement. Also not tested: free-threaded builds, 3.9/3.10 (below the project's `requires-python >= 3.11`), other OSes.

The corpus is 60 functions that parse everywhere (plain, closures with different captured values, defaults, f-strings including nested format specs, walrus, match, comprehensions, lambdas including one whose source fragment does not parse and so takes the bytecode path, decorators, type hints, nested functions/classes, star-args, global refs) plus 5 that only parse on 3.12+ (PEP 695 generics, PEP 701 f-strings). Two more (PEP 758, PEP 750) are gated for 3.14 and were skipped everywhere. The script also checks that its verbatim copy of v1 produces the same hashes as the real `honestsweep.hashing.code_hash` on 3.13.3 (it did, 0 mismatches).

## Results (v1 = what ships today)

Share of corpus functions whose `code_hash` differs. "compared" is the number of functions that exist on both sides (60 when 3.11 is involved, 65 otherwise).

| Pair | compared | v1 differs | v2 differs | tok differs |
|---|---|---|---|---|
| 3.11.15 vs 3.12.2 | 60 | 58 (97%) | 0 | 0 |
| 3.11.15 vs 3.12.9 | 60 | 58 (97%) | 0 | 0 |
| 3.11.15 vs 3.13.2 | 60 | 60 (100%) | 0 | 0 |
| 3.11.15 vs 3.13.3 | 60 | 60 (100%) | 0 | 0 |
| 3.12.2 vs 3.12.9 (patch) | 65 | 1 (2%) | 0 | 0 |
| 3.12.2 vs 3.13.x | 65 | 65 (100%) | 0 | 0 |
| 3.12.9 vs 3.13.x | 65 | 65 (100%) | 0 | 0 |
| 3.13.2 vs 3.13.3 (patch) | 65 | 0 | 0 | 0 |

So today: any minor-version upgrade changes essentially every hash. Patch releases are mostly safe but not always (see 3.12.2 vs 3.12.9).

## Which constructs differ and why

Compared `ast.dump` of single constructs across versions.

1. **3.11 to 3.12: `type_params=[]` appears.** PEP 695 added a `type_params` field to `FunctionDef`, `AsyncFunctionDef` and `ClassDef`. `ast.dump` prints it even when empty, so every function that contains a `def` or `class` changes. The 2 of 60 that did not change (`lambda_fragment_bytecode` and `closure_loop_default`) are the ones whose source fragment does not parse, so they take the bytecode path, and their bytecode happened to match between 3.11 and 3.12.
2. **3.12 to 3.13: `ast.dump` stops printing empty fields.** 3.13 added `show_empty=False` to `ast.dump`: `args=[]`, `keywords=[]`, `decorator_list=[]`, `type_params=[]`, `kw_defaults=[]`, `posonlyargs=[]` and `None`-valued fields (`kind`, `returns`, ...) are omitted. Example: `ClassDef(name='A', bases=[], keywords=[], body=[Pass()], decorator_list=[], type_params=[])` on 3.12 becomes `ClassDef(name='A', body=[Pass()])` on 3.13. This touches every function, hence 100%.
3. **3.12.2 vs later 3.12.x (patch level): stray empty constant.** A nested format spec such as `f"{n:{w}.{w}}"` parses on 3.12.2 with a trailing `Constant(value='')` inside the spec's `JoinedStr`; 3.12.9 and 3.11 do not emit it. Only `fstring_nested` differs. This is a parser bug fix in a patch release, so even same-minor upgrades can change hashes for f-string users.
4. **Bytecode fallback (lambdas whose source fragment does not parse).** `co_code` changes essentially every minor release (3.13 differs from 3.12; 3.11 vs 3.12 matched only by coincidence for the tiny corpus lambda). This path is inherently unstable and cannot be fixed by tweaking `ast.dump`.
5. **Not an AST problem, but notable:** the 3.12 tokenizer emits `FSTRING_START/MIDDLE/END` instead of one `STRING` token, and its C tokenizer raises on unbalanced fragments where the 3.11 pure-Python tokenizer did not. Any token-based scheme must handle both.

Things that did not differ: `Constant`, `match` nodes, walrus, comprehensions, lambdas, closures/defaults (captured values are JSON, not AST), f-string value/spec structure (apart from item 3), decorators (stripped), docstrings (stripped).

### 3.14 (reasoned, not measured)

Expect no new `ast.dump` formatting change after 3.13 (`show_empty` is the 3.13 behaviour and stays). 3.14 adds `TemplateStr`/`Interpolation` nodes (PEP 750 t-strings), only reached by code that uses t-strings, and PEP 758 (`except A, B:` without parentheses) which parses to the same AST as the parenthesized form. So v1 likely stays at 3.13-stable going to 3.14 for ordinary strategies, but this should be confirmed by running the script on a 3.14 interpreter.

## Candidate normalizations

Both are implemented in the benchmark so they can be measured. Neither can reproduce today's hashes, because v1's input is the version-specific `ast.dump` string. Any change is a new hash scheme.

**v2: canonical AST walk.** Same normalization as today (parse, strip docstrings, strip decorators, rename functions to `_`), then serialize with `ast.iter_fields`, skipping fields whose value is `None` or `[]` (except `Constant.value`, so `None` literals stay distinct), and dropping empty-string chunks inside `JoinedStr`. For the bytecode-fallback case, use whitespace-collapsed source text rather than bytecode or tokens.
- 0 of 60/65 differ across every pair above, including the 3.12.2 patch bug.
- Still semantic: it is the same tree, so what counts as "the same strategy" is unchanged (comments, docstrings, decorators, function name, formatting do not matter; renaming a variable or reordering statements does).
- Risk: future Python adds a new field with a non-empty default value on an existing node, or new node types with fields in a different order. The walk is generic, so only a new non-empty field on existing nodes would change hashes (and for those, the code is genuinely using a new feature). Dropping `None`/`[]` means adding an optional field that is empty is invisible, which is the point.

**tok: normalized token stream** (strip comments, blank lines, docstring, top decorators and the function name; re-join 3.12 f-string tokens into one string). Also 0 differences across versions, but:
- It is sensitive to formatting that the AST ignores (`(a)` vs `a`, quote style, trailing commas), so it would count harmless edits as new trials. That inflates N in the other direction.
- My implementation strips only the leading decorator stack of the outer function (all of it, including stacked decorators) but renames every `def` name, nested ones included. v1/v2 also strip nested decorators, which tok does not. Matching v1 semantics fully would need a parser anyway.
- Tokenizer behaviour itself changed in 3.12 (item 5).
Recommendation: v2, not tok.

Both v2 and tok are evidence from 5 interpreters on 3 minors, not a proof. A fuzz comparison against a larger real-strategy corpus is a cheap next step.

## Proposal: hash scheme versioning

Hard constraint: the ledger stores hashes only, not source. An old `code_hash` cannot be recomputed under a new scheme, and a v1 hash from a Python you no longer run cannot be matched to anything. So the migration has to collect data before it switches behaviour.

1. **Phase 1, additive (patch/minor release, no behaviour change).** Add ledger columns `hash_scheme INTEGER` (NULL or 1 for all existing rows) and `code_hash_v2 TEXT`. Keep computing v1 as `code_hash` and make caching/N use it exactly as today. Also write v2 into `code_hash_v2` for every new row. The existing `python_version` column already records which interpreter produced a row. The migration is an `ALTER TABLE ADD COLUMN`, same pattern as `run_id`/`grid_pos` in ledger.py.
2. **Phase 2, dual lookup (next minor).** Cache lookup tries the v2 cache_key first (rows with `code_hash_v2` populated), then the legacy v1 key. N is computed over an identity that is `code_hash_v2` when present, else `code_hash`. A study run entirely on Phase 1+ code has stable identity across Python upgrades. Rows written before Phase 1 stay on v1 identity: if the interpreter changed since, those trials look new, which is the behaviour users have today.
3. **Phase 3, v2 is primary.** New rows get `hash_scheme=2` and `code_hash` = v2. Keep reading `hash_scheme IS NULL OR 1` rows by their old hash. Document that v1 rows can only match when run on the same Python minor that wrote them.
4. **Warning, cheap and useful now, independent of the above.** When `python_version` of existing rows has a different major.minor than the running interpreter, log "code hashes from {old} will not match under {new}; trials will be re-run and counted again". This needs no schema change.
5. **Escape hatch for old ledgers.** A `honestsweep rehash` command can link rows after the fact only if the user still has the source and an interpreter of the old version: re-run v1 on the old interpreter, v2 anywhere, and write the pairing to `code_hash_v2`. Unavoidably manual.
6. **Double-counting rule.** Define N identity as `COALESCE(code_hash_v2, code_hash)` plus params. A trial that re-runs after an upgrade and is matched through v2 does not add to N. A trial that cannot be matched (pre-Phase-1 row, interpreter changed) does, and the warning in step 4 says so.

Tests needed with the real change (not part of this note): v2 equals itself across the corpus snapshots below; v1 output for pinned strategies stays identical on the supported interpreters; ledger migration idempotent; N unchanged when the same strategy is re-run with a mocked different v1 hash but the same v2.

Pinned-hash CI idea: store a snapshot of v2 hashes for the benchmark corpus and run CI across the 3.11 to 3.14 matrix (the repo already tests several versions). A mismatch then fails CI before a release, rather than a user finding out after upgrading Python.

## Reproduce

```
python3.11 benchmarks/code_hash_cross_python.py > out-3.11.json   # repeat per interpreter
python3 benchmarks/code_hash_cross_python.py --compare out-*.json
```

If `honestsweep` is importable the run also asserts the verbatim v1 copy matches the real `code_hash`.
