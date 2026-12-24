# Crafter Pixel Agent

A scripted player for the [Crafter](https://github.com/danijar/crafter)
benchmark. It sees only the 64x64 image, and no model runs while it plays. The
program was written by a large language model (Claude) that had read the game's
source code, so it belongs in the benchmark's **External Knowledge** category.

## Result

| Agent | Score (%) | Mean achievements |
| :-- | --: | --: |
| **Pixel agent** | **94.6±1.8** | **95.0%** |
| Human ([Crafter README](https://github.com/danijar/crafter#external-knowledge)) | 50.5±6.8 | |
| SPRING ([Crafter README](https://github.com/danijar/crafter#external-knowledge)) | 27.3±1.2 | |

500 worlds (seeds 900000 to 900499) in 5 groups of 100, up to 10,000 steps each,
run once after the code was frozen. ± is the standard deviation over the 5
groups, which scored 96.8, 96.6, 94.2, 93.3 and 92.4. Every fifth seed belongs to
the same group. The agent unlocked all 22
achievements in 73% of worlds, in a median of 1,330 steps. It died before
finishing in 25% and ran out of time in 2%. The human column below is computed
from the human episodes in the Crafter repository.

| Achievement | Agent (%) | Human (%) |
| :-- | --: | --: |
| Collect Diamond | 73.6 | 12 |
| Eat Plant | 83.4 | 8 |
| Make Iron Sword | 83.6 | 22 |
| Make Iron Pickaxe | 85.4 | 26 |
| Collect Iron | 89.2 | 53 |
| Defeat Skeleton | 92.2 | 31 |
| Collect Coal | 95.0 | 86 |
| Place Furnace | 96.8 | 32 |
| Make Stone Sword | 97.4 | 78 |
| Make Stone Pickaxe | 98.0 | 78 |
| Place Plant | 98.4 | 24 |
| Wake Up | 98.8 | 73 |
| Defeat Zombie | 99.4 | 84 |
| Place Stone | 99.4 | 90 |
| Collect Drink | 99.6 | 92 |
| Eat Cow | 99.6 | 89 |
| Make Wood Sword | 99.6 | 45 |
| Collect Stone | 99.8 | 100 |
| Collect Sapling | 100.0 | 67 |
| Collect Wood | 100.0 | 100 |
| Make Wood Pickaxe | 100.0 | 100 |
| Place Table | 100.0 | 100 |

## Replication

The headline above is the first and pre-planned test. Two later checks used the
same frozen code:

| Test | Worlds | Score (%) |
| :-- | :-- | --: |
| Final test | seeds 900000 to 900499 | 94.6±1.8 |
| Second test | 500 new worlds, seeds 950000 to 950499 | 94.5±0.8 |
| Final test repeated | seeds 900000 to 900499 | 94.1±1.0 |

The second test ran the agent in a separate process that received only the raw
image bytes. It used Crafter's own recorder and scoring code, and played every
episode to its end (reward 20.2). With the same setup, random actions score 1.6,
matching the Crafter README, and this agent scores 2.1 when it is shown images
from a different world. Scripts and episodes are in [`replication`](replication).

## How it works

- `vision.py` reads the image by comparing it with the game's own textures. At
  night it inverts the game's darkness formula and solves for the noise in each
  pixel.
- `agent.py` keeps a map of what it has seen, picks a goal from the known
  technology tree, and walks there by shortest-path search. It counts its own
  steps to know the time of day.
- `evaluate.py` runs many worlds in parallel and prints the score.

## What to know when comparing

- The agent has a lot of built-in knowledge from the game's source code: rules,
  costs, timings, textures, the world size, the starting position, how far away
  the world keeps updating, and how monsters, cows, arrows and plants behave.
- Search weights, cow density and about 30 thresholds were set by hand and tuned
  on practice worlds. Some of these statistics were measured by reading the full
  hidden map of practice worlds.
- While playing, the agent gets no map, no internal game state and no way to
  save or rewind.
- About 120 million practice steps were used to debug and tune the program. At
  least 97 million are logged and the rest is an estimate. They were on other
  worlds than the tests above.
- Most practice used a faster development mode that read the visible area from
  the game state instead of decoding the image. That mode is not included here.
  The final test used real images only.
- An episode stops once all 22 achievements are unlocked. This cannot change a
  success rate, but it means the full-length reward was only measured in the
  second test.
- A single world can end very differently when it is run again, because the game
  iterates over objects in an order that Python does not fix. When the final test
  was repeated, 152 of 500 worlds switched between all 22 achievements and fewer.
  Only the average is stable.

## Usage

The final test used Python 3.12 and Crafter 1.8.3 at commit `e04542a`:

```sh
pip install "git+https://github.com/danijar/crafter@e04542a"
python pixel_agent/evaluate.py --start 900000 --episodes 100 --groups 5
```

On Windows, turn on Python's UTF-8 mode before installing. Otherwise Crafter's
`setup.py` fails with a `UnicodeDecodeError`:

```powershell
$env:PYTHONUTF8 = "1"
```

Use `--workers` to set the number of parallel processes and `--out` to save
every episode to a file.

## Results files

- [`results/final_900000_5x100.jsonl`](results/final_900000_5x100.jsonl): every
  episode of the final test.
- [`results/episode_70216.mp4`](results/episode_70216.mp4): one full episode with
  all 22 achievements in 664 steps. It was the fastest of 40 practice worlds, so
  it is not typical, and running that seed again will not reproduce it.

## License

MIT. Crafter itself is by Danijar Hafner and also MIT licensed.
