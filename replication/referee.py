"""Separate evaluator that does not import pixel_agent. Official env and recorder, full episodes.

python replication/referee.py MODE START COUNT WORKERS OUTDIR REPO_DIR CRAFTER_DIR
MODE is agent, random (random actions) or blind (images from a different world).
CRAFTER_DIR is the folder that contains the crafter package.
"""
import os, sys, json, subprocess, pathlib, time, multiprocessing as mp
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k] = '1'
mode, start, count, workers, outdir, repo, crafter_dir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7]
sys.path.insert(0, crafter_dir)
import numpy as np, crafter
HERE = os.path.dirname(os.path.abspath(__file__))
def play(seed):
    assert os.path.abspath(crafter.__file__).startswith(os.path.abspath(crafter_dir))
    d = pathlib.Path(outdir) / str(seed)
    env = crafter.Recorder(crafter.Env(seed=seed), str(d), save_stats=True, save_video=False, save_episode=False)
    twin = crafter.Env(seed=seed + 5000000) if mode == 'blind' else None
    obs = env.reset(); shown = twin.reset() if twin else obs
    if mode == 'random':
        rng = np.random.RandomState(seed)
    else:
        p = subprocess.Popen([sys.executable, os.path.join(HERE, 'player.py'), repo, crafter_dir], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        assert p.stdout.read(1) == b'R'
    done, n, err, first = False, 0, '', {}
    while not done:
        if mode == 'random': a = int(rng.randint(17))
        else:
            assert shown.shape == (64, 64, 3) and shown.dtype == np.uint8
            p.stdin.write(shown.tobytes()); r = p.stdout.read(1)
            if len(r) != 1: err = p.stderr.read().decode()[-500:]; a = None; break
            a = r[0]
        obs, _, done, info = env.step(a); n += 1; shown = obs
        for k, v in info['achievements'].items():
            if v and k not in first: first[k] = n
        if twin:
            shown, _, td, _ = twin.step(a)
            if td: shown = twin.reset()
    if mode != 'random': p.stdin.close(); p.wait()
    if err:  # A crash ends the episode; keep what the game had recorded.
        s = {'length': n, 'reward': 0.0, **{'achievement_' + k: v for k, v in info['achievements'].items()}}
        (d / 'stats.jsonl').write_text(json.dumps(s) + '\n')
    return seed, n, err, int(info['inventory']['health']), first
if __name__ == '__main__':
    assert not pathlib.Path(outdir).exists(), 'refusing to overwrite an earlier run'
    pathlib.Path(outdir).mkdir(parents=True); t = time.time()
    with mp.Pool(workers) as pool: R = list(pool.imap(play, range(start, start + count), chunksize=1))
    json.dump(R, open(os.path.join(outdir, 'meta.json'), 'w'))
    print(mode, 'episodes', len(R), 'steps', sum(r[1] for r in R), 'crashes', sum(bool(r[2]) for r in R), 'seconds', round(time.time() - t), next((r[2] for r in R if r[2]), ''))
