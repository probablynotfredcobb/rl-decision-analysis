"""
Gets the public replays the study used, at the exact versions it used, into replays/<owner>__<repo>/<path>.

  python fetch_replays.py [1v1|2v2]        both modes if you leave it out (225 files, about 320 MB on disk)

They are other people's uploads sitting in public GitHub projects, so they are fetched, not bundled.
"""
import collections, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ENV = {**os.environ, "GIT_LITERAL_PATHSPECS": "1", "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
def git(d, *a, **k): return subprocess.run(["git", "-C", d, *a], check=True, env=ENV, capture_output=True, text=True, **k).stdout

want = collections.defaultdict(list); mode = sys.argv[1] if len(sys.argv) > 1 else None
for g in json.load(open(os.path.join(HERE, "games.json"))):
    if mode in (None, g["mode"]): want[g["repo"], g["commit"]].append(g)
bad = n = 0
for (repo, commit), games in want.items():
    d = os.path.join(HERE, "replays", repo.replace("/", "__")); os.makedirs(d, exist_ok=True)
    if not os.path.isdir(os.path.join(d, ".git")): git(d, "init", "-q"); git(d, "remote", "add", "origin", f"https://github.com/{repo}")
    git(d, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git(d, "checkout", "-q", commit, "--pathspec-from-file=-", "--pathspec-file-nul", input="\0".join(sorted({g["path"] for g in games})))
    for g in games: ok = git(d, "hash-object", "--no-filters", "--", g["path"]).strip() == g["blob"]; n += 1; bad += not ok
    print(f"{repo}: {len(games)} replays")
print(f"{n} replays in place" + (f", {bad} do NOT match the study's copies" if bad else ", all identical to the study's copies"))
