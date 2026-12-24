"""Runs the pixel agent on many worlds and prints the Crafter score.

The agent receives the image and nothing else. An episode is stopped early
only once all 22 achievements are unlocked, which cannot change any success
rate because achievements are never lost.
"""
import argparse
import collections
import json
import multiprocessing
import os
import pathlib
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
  os.environ.setdefault(key, '1')

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import crafter
from pixel_agent import agent as agentlib

EYES = None


def play(args):
  global EYES
  seed, length = args
  from pixel_agent import vision
  EYES = EYES or vision.Vision()
  env = crafter.Env(seed=seed, length=length)
  agent = agentlib.Agent(EYES)
  obs = env.reset()
  total, step, done, unlocked = 0.0, 0, False, {}
  trail = collections.deque(maxlen=12)
  goals = collections.Counter()
  error = None
  hurt = collections.Counter()
  health = 9
  while not done and len(unlocked) < 22:
    try:
      action = agent.act(obs)
    except Exception as e:  # Counted as a failure and reported.
      import traceback
      error = traceback.format_exc()[-600:]
      break
    goals[agent.goal] += 1
    trail.append((agent.goal, agent.last, agent.inv['health']))
    obs, reward, done, info = env.step(action)
    total += reward
    step += 1
    change = int(info['inventory']['health']) - health
    health += change
    if change < 0:
      near = {o.split('-')[0] for c, o in agent.objs.items()
              if agentlib.l1(c, agent.pos) <= 3}
      cause = 'zombie' if 'zombie' in near else (
          'arrow' if near & {'arrow', 'skeleton'} else 'other')
      asleep = '-asleep' if agent.sleeping else ''
      hurt[cause + asleep] -= change
      if cause != 'other':
        hurt[f'{cause}@{agent.phase() // 30 * 30}'] -= change
        hurt[f'{cause} in {agent.goal}'] -= change
    for name, count in info['achievements'].items():
      if count and name not in unlocked:
        unlocked[name] = step
  return {
      'seed': seed, 'length': step, 'reward': round(float(total), 1),
      'died': health <= 0, 'unlocked': unlocked, 'error': error,
      'drift': agent.drift, 'lost_farms': agent.lost_farms,
      'hurt': dict(hurt), 'belief': sorted(agent.done), 'goals': dict(goals),
      'needs': {k: int(info['inventory'][k]) for k in (
          'food', 'drink', 'energy')},
      'trail': [list(x) for x in trail]}


def score(percents):
  return np.exp(np.log(1 + np.asarray(percents)).mean(-1)) - 1


def rates(episodes):
  names = crafter.constants.achievements
  return {
      name: 100 * np.mean([name in e['unlocked'] for e in episodes])
      for name in names}


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--start', type=int, default=0)
  parser.add_argument('--episodes', type=int, default=48)
  parser.add_argument('--groups', type=int, default=1)
  parser.add_argument('--length', type=int, default=10000)
  parser.add_argument('--workers', type=int, default=24)
  parser.add_argument('--out', type=str, default='')
  args = parser.parse_args()
  begin = time.time()
  seeds = range(args.start, args.start + args.episodes * args.groups)
  with multiprocessing.Pool(args.workers) as pool:
    episodes = list(pool.imap(
        play, [(s, args.length) for s in seeds], chunksize=1))
  if args.out:
    pathlib.Path(args.out).write_text(
        '\n'.join(json.dumps(e) for e in episodes))
  groups = [
      episodes[i::args.groups] if args.groups > 1 else episodes
      for i in range(args.groups)]
  scores = [score(list(rates(g).values())) for g in groups]
  table = rates(episodes)
  print(f'episodes {len(episodes)}  steps {sum(e["length"] for e in episodes)}'
        f'  seconds {time.time() - begin:.0f}')
  print(f'score {np.mean(scores):.1f} +- {np.std(scores):.1f}'
        f'  mean achievements {np.mean(list(table.values())):.1f}%'
        f'  died {100 * np.mean([e["died"] for e in episodes]):.0f}%'
        f'  median length {np.median([e["length"] for e in episodes]):.0f}')
  for name, value in sorted(table.items(), key=lambda kv: kv[1]):
    print(f'  {name:<20} {value:5.1f}')


if __name__ == '__main__':
  main()
