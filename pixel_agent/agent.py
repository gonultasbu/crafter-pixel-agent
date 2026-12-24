"""A scripted Crafter player that sees only the 64x64 image.

The agent keeps a map of everything it has seen, picks a goal from the known
technology tree, and moves with shortest-path search over (cell, facing).
"""
import numpy as np

from crafter import constants
from pixel_agent import vision

N = 66  # 64x64 world with a one-cell border.
ACTIONS = {name: i for i, name in enumerate(constants.actions)}
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
MOVES = ('move_left', 'move_right', 'move_up', 'move_down')
DELTA = (-N, N, -1, 1)
BACK = (1, 0, 3, 2)
FREE, WALL, DIG, WATER, LAVA, UNKNOWN = range(6)
WALK = ('grass', 'sand', 'path')
# Times are steps within each 300-step day unless noted.
FARM_UNTIL = 150  # No new farm after this time.
FARM_FROM = 70  # Total steps after which a farm may precede the stone tools.
FARM_RANGE = 20  # A farm this close makes another one unnecessary.
FIRST = 90  # Total steps after which the sapling is planted anywhere.
NEARFARM = 14  # Plants only grow while the player is around.
EVENING = 105  # Fill up on water and food from here on if it is close.
LATE = 135  # No more long trips from here on.
DIVE = 140  # Head for the inside of a mountain from here on.
WARY = 145  # Take shelter from here on once a zombie shows up.
STAY = 30  # Zombies may linger this long into the new day.
BRAVE = 8  # At this health, step out past a single zombie.
EARLY = 8  # Take shelter this much earlier per missing health point.
TIRED = 3  # Energy at which mining stops for sleep.
SCOUT = 6  # Look for water at this level if none is known.
EVEFOOD = 6  # Eat before the night at this level if a cow is known.
TOPUP = 6  # Look for cows at this level in the afternoon.
NOON = 60
SCOUTEND = 140
FIRSTEVE = 7  # The same for the first evening.
NEAREAT, NEARDIST = 5, 6  # Eat at this level if a cow is this close.
ECON = 3  # Detour worth taking per missing unit of food.
STONES, STONEWALK, STOCK = 105, 15, 5  # Collect stones for the evening.
CRAFT = 40  # Finish the iron tools first if a station is this close.
MOVE = 0.25  # Share of a cow moving in each direction within two steps.
STALE = 1000  # Steps after which a known place is worth searching again.
HALO = 2  # Keep this distance to zombies where possible.
DUSK, DAWN = 165, 285  # Within each 300-step day.
BRIDGE = 9  # Filled water turns into path, where skeletons can appear.
SOLID = ('stone', 'coal', 'iron', 'diamond', 'tree', 'void')
MOUNTAIN = ('stone', 'path', 'coal', 'iron', 'diamond', 'lava', 'furnace')
TOOL = {
    'stone': 'wood_pickaxe', 'coal': 'wood_pickaxe',
    'iron': 'stone_pickaxe', 'diamond': 'iron_pickaxe'}
PLANTS = ('plant', 'plant-ripe')


def l1(a, b):
  return abs(a // N - b // N) + abs(a % N - b % N)


class Agent:

  def __init__(self, eyes=None):
    self.eyes = eyes or vision.Vision()
    self.reset()

  def reset(self):
    self.t = 0
    self.pos = 33 * N + 33
    self.dir = 3
    self.mat = [None] * (N * N)
    for i in range(N):
      for c in (i, (N - 1) * N + i, i * N, i * N + N - 1):
        self.mat[c] = 'void'
    self.objs = {}
    self.cows = {}
    self.skeletons = {}
    self.inv = None
    self.done = set()
    self.last = None
    self.sleeping = False
    self.farms = {}  # Planted cells with their age and ripeness.
    self.plan = None  # Farm under construction: cell, door, deadline.
    self.sealed = None
    self.deep = False
    self.shallows, self.shallow_at = None, -1
    self.target = None
    self.target_until = 0
    self.damage = 0
    self.goal = ''
    self.drift = 0
    self.drinking = False
    self.mode = None  # The activity being carried out until it is finished.
    self.tired = False
    self.fill = 0
    self.nodive = 0
    self.nofood = -1
    self.stocking = True
    self.nofarm = 0
    self.plugs = 0
    self.picked = -9
    self.banned = {}
    self.dropped = -999
    self.dusk = DUSK
    self.dug = None
    self.herd = np.zeros((N, N))  # Expected number of cows per known cell.
    self.walk = np.ones((N, N))
    self.turf = np.zeros((N, N))
    self.walk[[0, -1]] = self.walk[:, [0, -1]] = 0
    self.near = np.abs(np.arange(N)[:, None] - np.arange(N)[None])
    self.seen_at = np.full(N * N, -10000)
    self.lost_farms = 0
    self.site = None
    self.blocked_at = -99
    self.extra, self.extra_at = {}, -1
    self.sealed = None

  # Perception and memory

  def observe(self, obs):
    frame = self.eyes.read(obs, self.t)
    prev, self.inv = self.inv, frame.inventory
    was_asleep, self.sleeping = self.sleeping, frame.sleeping
    if was_asleep and not self.sleeping and self.inv['energy'] >= 9:
      self.done.add('wake_up')
    for cell, farm in self.farms.items():
      farm['age'] += l1(self.pos, cell) < 18
    self._wander()
    if frame.sleeping:
      return
    self.dir = DIRS.index(tuple(frame.facing))
    self._locate(frame)
    before = self.objs
    self.objs = {}
    seen = set()
    for (dx, dy), mat in frame.mats.items():
      cell = self.pos + dx * N + dy
      x, y = self.pos // N + dx, self.pos % N + dy
      if not (1 <= x <= 64 and 1 <= y <= 64):
        continue
      if self.mat[cell] != mat:
        self.walk[x, y] = mat in WALK
        self.turf[x, y] = mat == 'grass'
      self.mat[cell] = mat
      seen.add(cell)
      self.seen_at[cell] = self.t
      obj = frame.objs.get((dx, dy))
      if obj:
        self.objs[cell] = obj
      self.herd[x, y] = obj == 'cow'
    for memory, name in ((self.cows, 'cow'), (self.skeletons, 'skeleton')):
      for cell in [c for c in memory if c in seen]:
        del memory[cell]
      for cell, obj in self.objs.items():
        if obj == name:
          memory[cell] = self.t
    self._results(prev, before)
    for cell in [c for c in self.farms if c in seen]:
      if self.objs.get(cell) in PLANTS:
        self.farms[cell]['ripe'] = self.objs[cell] == 'plant-ripe'
      else:
        del self.farms[cell]
        self.lost_farms += 1

  def _wander(self):
    """Moves the expected cows around; far away ones stand still."""
    if self.t % 2:
      return
    x, y = self.pos // N, self.pos % N
    a, b = slice(max(0, x - 19), x + 20), slice(max(0, y - 19), y + 20)
    active = (self.near[x, a][:, None] + self.near[y, b][None]) < 18
    walk = self.walk[a, b]
    flow = self.herd[a, b] * active * MOVE
    new = self.herd[a, b].copy()
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
      out = flow * np.roll(walk, -sign, axis)
      new += np.roll(out, sign, axis) - out
    self.herd[a, b] = new
    self.herd += 2e-5 * self.turf

  def _locate(self, frame):
    def misses(pos):
      count = 0
      for (dx, dy), mat in frame.mats.items():
        cell = pos + dx * N + dy
        if 0 <= cell < N * N and self.mat[cell] not in (None, mat):
          count += 1
      return count
    base = misses(self.pos)
    if base > 6:
      options = [self.pos] + [self.pos + d for d in DELTA]
      best = min(options, key=misses)
      if best != self.pos:
        self.drift += 1
        self.pos = best

  def _results(self, prev, before):
    if not prev or not self.last:
      return
    inv, done, action = self.inv, self.done, self.last
    for name in ('wood', 'stone', 'coal', 'iron', 'diamond', 'sapling'):
      if inv[name] > prev[name]:
        done.add('collect_' + name)
    for name in constants.make:
      if inv[name] > 0:
        done.add('make_' + name)
    front = self.pos + DELTA[self.dir]
    if action == 'place_stone' and inv['stone'] < prev['stone']:
      done.add('place_stone')
    if action == 'place_table' and self.mat[front] == 'table':
      done.add('place_table')
    if action == 'place_furnace' and self.mat[front] == 'furnace':
      done.add('place_furnace')
    if action == 'place_plant' and inv['sapling'] < prev['sapling']:
      done.add('place_plant')
      if self.plan:
        self.farms[front] = {'age': 0, 'ripe': False}
      self.plan = None
    if action == 'do':
      target = before.get(front)
      if self.mat[front] == 'water' and inv['drink'] >= prev['drink']:
        done.add('collect_drink')
      if target == 'cow' and (inv['food'] > prev['food'] or not any(
          o == 'cow' and l1(c, front) <= 1 for c, o in self.objs.items())):
        done.add('eat_cow')
      if target == 'plant-ripe' and self.objs.get(front) != 'plant-ripe':
        done.add('eat_plant')
        if front in self.farms:
          self.farms[front]['age'] = 0
      if target in ('zombie', 'skeleton'):
        self.damage += self._power(prev)
        need = 5 if target == 'zombie' else 3
        close = any(
            o == target and l1(c, front) <= 2 for c, o in self.objs.items())
        if self.damage >= need and not close:
          done.add('defeat_' + target)
          self.damage = 0
    if not any(o in ('zombie', 'skeleton') for o in self.objs.values()):
      self.damage = 0

  def _power(self, inv):
    if inv['iron_sword']:
      return 5
    if inv['stone_sword']:
      return 3
    return 2 if inv['wood_sword'] else 1

  # Search

  def kinds(self, use_farm=None):
    inv = self.inv
    table = {
        None: UNKNOWN, 'void': WALL, 'grass': FREE, 'sand': FREE,
        'path': FREE, 'tree': DIG, 'table': WALL, 'furnace': WALL}
    for mat, tool in TOOL.items():
      table[mat] = DIG if inv[tool] else WALL
    bridge = inv['stone'] >= 1 and inv['wood_pickaxe']
    table['water'] = WATER if bridge else WALL
    table['lava'] = LAVA
    kinds = [table[m] for m in self.mat]
    for cell in self.objs:
      kinds[cell] = WALL
    for cell in self.crops():
      if cell in self.farms:
        kinds[cell] = WALL
      if cell != use_farm:
        for d in DELTA:
          if self.mat[cell + d] not in WALK and kinds[cell + d] != LAVA:
            kinds[cell + d] = WALL
    self.can_bridge = bool(bridge)
    if self.sealed is not None and use_farm is None:
      self._seal(kinds)
    elif self.deep:
      for c in np.flatnonzero(self.shallow().ravel()):
        kinds[int(c)] = WALL
    return kinds

  def shallow(self):
    """Cells that zombies can reach quickly because grass is near."""
    if self.shallow_at != self.t:
      grass = np.array([m == 'grass' for m in self.mat]).reshape((N, N))
      self.shallows, self.shallow_at = box(grass, 3, 3) > 0, self.t
    return self.shallows

  def crops(self):
    return list(self.farms) + ([self.plan[0]] if self.plan else [])

  def _seal(self, kinds):
    """Forbids any step or dig that would open the tunnel to the outside."""
    inside = self.sealed
    opened = [
        (m is None or m in WALK) and c not in inside
        for c, m in enumerate(self.mat)]
    self.can_bridge = False
    for c, until in self.banned.items():
      if until > self.t:
        kinds[c] = WALL
    for c, k in enumerate(kinds):
      if k == DIG:
        if opened[c - N] or opened[c + N] or opened[c - 1] or opened[c + 1]:
          kinds[c] = WALL
      elif k == FREE:
        if c not in inside:
          kinds[c] = WALL
      elif k == UNKNOWN:
        kinds[c] = WALL

  def phase(self):
    return self.t % 300

  def night(self):
    """Zombies multiply on grass in this part of the day."""
    p = self.phase()
    return self.dusk <= p < DAWN or (p < DAWN - 300 and self.t >= 300)

  def dawn(self):
    """Steps left until grass is safe again."""
    return (DAWN - self.phase()) % 300 if self.night() else 0

  def penalties(self):
    if self.extra_at == self.t:
      return self.extra
    extra = {}
    if self.night():
      grass = np.array([m == 'grass' for m in self.mat]).reshape((N, N))
      near = box(grass, 3, 3).ravel() > 0
      extra = {int(c): 4 for c in np.flatnonzero(near)}
      for c in np.flatnonzero(grass.ravel()):
        extra[int(c)] = 8
    for cell, obj in self.objs.items():
      if obj == 'zombie':
        for dx in range(-HALO, HALO + 1):
          for dy in range(-HALO, HALO + 1):
            away = abs(dx) + abs(dy)
            near = cell + dx * N + dy
            if away <= HALO and 0 <= near < N * N:
              extra[near] = max(
                  extra.get(near, 0), 7 if away <= 2 else 4 if away == 3 else 2)
      elif obj == 'skeleton' and 'defeat_skeleton' in self.done:
        for d in DELTA:
          for k in range(1, 6):
            if self.mat[cell + d * k] not in WALK:
              break
            extra[cell + d * k] = 4
    self.extra, self.extra_at = extra, self.t
    return extra

  def search(self, goals, limit=400, kinds=None):
    """Returns (cost, action) for the cheapest goal state cell * 4 + dir."""
    if not goals:
      return None
    kinds = kinds or self.kinds()
    extra = self.penalties()
    start = self.pos * 4 + self.dir
    if start in goals and not goals[start]:
      return 0, None
    buckets = [[] for _ in range(limit + 80)]
    buckets[0].append((start, None))
    done = set()
    best = None
    bridge = self.can_bridge
    mat, objs = self.mat, self.objs
    for g in range(limit):
      if best and best[0] <= g:
        return best
      for state, first in buckets[g]:
        if state in done:
          continue
        done.add(state)
        if state in goals:
          total = g + goals[state]
          if best is None or total < best[0]:
            best = (total, first)
        cell, d = state >> 2, state & 3
        for d2 in range(4):
          n = cell + DELTA[d2]
          k = kinds[n]
          if k == FREE:
            nxt, cost, act = n * 4 + d2, 1, MOVES[d2]
            if extra:
              cost += extra.get(n, 0)
          elif k == UNKNOWN:
            nxt, cost, act = n * 4 + d2, 2, MOVES[d2]
          elif d2 != d:
            if k == LAVA or (
                k == WALL and mat[n] in WALK and n not in objs):
              continue
            nxt, cost, act = cell * 4 + d2, 1, MOVES[d2]
          elif k == DIG:
            nxt, cost, act = n * 4 + d2, 2, 'do'
          elif (k == WATER or k == LAVA) and bridge:
            nxt, cost, act = n * 4 + d2, BRIDGE, 'place_stone'
          else:
            continue
          if nxt not in done:
            buckets[g + cost].append((nxt, first or act))
    return best

  def facing(self, cells, extra=0):
    goals = {}
    for cell in cells:
      bonus = cells[cell] if isinstance(cells, dict) else extra
      for d in range(4):
        goals[(cell - DELTA[d]) * 4 + d] = bonus
    return goals

  def standing(self, cells):
    return {c * 4 + d: 0 for c in cells for d in range(4)}

  def known(self, mat, radius=None):
    cells = [c for c, m in enumerate(self.mat) if m == mat]
    if mat in ('stone', 'tree', 'water'):
      fences = {c + d for c in self.crops() for d in DELTA}
      cells = [c for c in cells if c not in fences]
    if radius:
      cells = [c for c in cells if l1(c, self.pos) <= radius]
    return cells

  def interact(self, cells, action, limit=400, kinds=None, extra=0):
    found = self.search(self.facing(cells, extra), limit, kinds)
    if not found:
      return None
    return found[0], found[1] or action

  # Decisions

  def act(self, obs):
    self.observe(obs)
    if self.sleeping:
      action = 'noop'
    else:
      if self.phase() < 100:
        self.dusk = DUSK
      else:
        self.dusk = min(
            self.dusk, DUSK - EARLY * max(0, 6 - self.inv['health']))
      action = self.decide() or self.fallback()
      action = self._guard(self._safe(action))
      if action in MOVES:
        d = MOVES.index(action)
        n = self.pos + DELTA[d]
        self.dir = d
        if self.mat[n] in WALK and n not in self.objs:
          self.pos = n
    self.last = action
    self.t += 1
    return ACTIONS[action]

  def _safe(self, action):
    if action in MOVES:
      n = self.pos + DELTA[MOVES.index(action)]
      if self.mat[n] in ('lava', None):
        return 'noop'
    return action

  def fallback(self):
    self.goal = 'fallback'
    for d in np.random.RandomState(self.t).permutation(4):
      n = self.pos + DELTA[d]
      if self.mat[n] in WALK and n not in self.objs:
        return MOVES[d]
    return 'noop'

  def decide(self):
    self.sealed, self.deep = None, False
    action = self.fight()
    if action:
      return action
    if self.night() and self.mode in ('eat', 'drink') and (
        self.t - self.dropped > 100 and self.inv['wood_pickaxe']):
      inv = self.inv
      dying = min(inv['food'], inv['drink']) == 0
      close = self.water(4) if self.mode == 'drink' else self.beef(5)
      if not dying and not close:
        self.mode, self.fill, self.dropped = None, 0, self.t
    tried = set()
    while True:
      if not self.mode:
        self.mode = next(
            (m for m in self.wishes() if m not in tried), 'work')
      mode = self.mode
      action = getattr(self, 'do_' + mode)()
      if mode == 'work' or not action:
        self.mode = None
      elif self.phase() == LATE and mode == 'eat':
        self.mode = None
      if action or mode == 'work':
        return action
      tried.add(mode)

  def wishes(self):
    """Activities that are due now, most urgent first."""
    inv, p = self.inv, self.phase()
    food, drink = inv['food'], inv['drink']
    urgent = [m for v, m in sorted([(drink, 'drink'), (food, 'eat')]) if v <= 3]
    if inv['wood_pickaxe'] and (self.night() or self.besieged()):
      dying = min(food, drink) == 0 and self.dawn() / 16 > inv['health'] - 2
      return (urgent if dying else []) + ['night']
    if p >= LATE:
      # Too late for long trips: only take what is close by.
      reach = {'drink': lambda n: self.water(n), 'eat': lambda n: self.beef(n)}
      urgent = [m for m in urgent if reach[m](14 if inv[
          'drink' if m == 'drink' else 'food'] else 30)]
    wishes = urgent
    if inv['health'] <= 3 and self.hostile():
      wishes = wishes + ['rest'] if min(food, drink) <= 1 else (
          ['rest'] + wishes)
    if self.craftable():
      wishes.append('craft')
    if inv['energy'] <= 1 and inv['wood_pickaxe']:
      wishes.append('sleep')
    if STONES <= p < DUSK and inv['stone'] < STOCK and inv['wood_pickaxe']:
      wishes.append('stones')
    if EVENING <= p < DUSK:
      if drink <= 6 and self.water(30):
        wishes.append('drink')
      if food <= EVEFOOD and self.beef(30):
        wishes.append('eat')
    if drink <= 6 and self.water(4) or drink <= 7 and self.water(2):
      wishes.append('drink')
    if (food <= NEAREAT or 'eat_cow' not in self.done) and self.beef(NEARDIST):
      wishes.append('eat')
    elif self.t >= 60 and 4 <= food <= 8 and (
        'cow' in self.objs.values()) and self.beef(ECON * (9 - food)):
      wishes.append('eat')
    if SCOUT and p < (SCOUTEND if food <= 5 else 120):
      if drink <= SCOUT and not self.known('water'):
        wishes.append('scout_water')
      if food <= max(FIRSTEVE if 90 <= self.t < 300 else 0, (
          TOPUP if p >= NOON and self.t >= 300 else SCOUT - 1)):
        wishes.append('eat' if self.beef(40) else 'scout_cow')
    if p >= DIVE and p < DUSK:
      wishes.append('night')
    return wishes

  def hostile(self):
    return any(o in ('zombie', 'skeleton') for o in self.objs.values())

  def craftable(self):
    inv = self.inv
    need = (not inv['iron_pickaxe']) + (not inv['iron_sword'])
    if not inv['stone_pickaxe'] or not min(
        need, inv['iron'], inv['coal'], inv['wood']):
      return False
    if inv['wood'] >= need + 2 and inv['stone'] >= 4:
      return True
    return self.make_at(['table', 'furnace'], '', CRAFT) is not None or (
        inv['stone'] >= 4 and self.make_at(['table'], '', 12) is not None)

  def do_craft(self):
    """Do not get distracted while the iron tools are within reach."""
    if self.night() or not self.craftable():
      return None
    action = self.iron_tools()
    if self.goal not in ('iron tools', 'new station'):
      return None
    return action

  def do_stones(self):
    if self.inv['stone'] >= STOCK + 2 or self.night():
      return None
    self.goal = 'stones for night'
    found = self.interact(self.known('stone'), 'do', STONEWALK)
    return found and found[1]

  def do_work(self):
    return self.progress()

  def do_drink(self):
    if self.inv['drink'] >= 9:
      return None
    found = self.water(400 if self.inv['drink'] <= 3 else 40)
    if found:
      self.goal = 'drink'
      return found[1]
    if self.inv['drink'] > 3:
      return None
    self.goal = 'search water'
    return self.explore('water')

  def do_scout_water(self):
    """Find water well before it is needed."""
    if self.known('water') or self.phase() >= 120:
      return None
    self.goal = 'search water'
    return self.explore('water')

  def do_scout_cow(self):
    if self.phase() >= (SCOUTEND if self.inv['food'] <= 5 else 120) or (
        self.inv['drink'] <= 3 or self.beef(40)):
      return None
    self.goal = 'search cow'
    return self.explore('cow')

  def do_eat(self):
    """Hunt until one more cow has been eaten."""
    food = self.inv['food']
    if self.fill == 99 and 'eat_cow' in self.done or (
        self.fill and food >= self.fill):
      self.fill = 0
      return None
    if not self.fill:
      self.fill = min(9, food + 3) if 'eat_cow' in self.done else 99
    if self.inv['drink'] <= 3 and (
        self.inv['drink'] < food or self.water(10)):
      self.fill = 0
      self.mode = 'drink'
      return self.do_drink()
    action = self.harvest(80)
    if not action:
      found = self.beef(400 if food <= 3 else 40)
      if found:
        self.goal = 'eat'
        action = found[1]
      elif food <= 3:
        self.goal = 'search cow'
        action = self.explore('cow')
    if not action:
      self.fill = 0
    return action

  def do_rest(self):
    inv = self.inv
    if inv['health'] >= 7 or min(inv['food'], inv['drink']) <= 1 or not (
        self.night() or self.hostile()):
      return None
    self.goal = 'recover'
    return self.shelter()

  def do_sleep(self):
    if self.inv['energy'] >= 6 or min(
        self.inv['food'], self.inv['drink']) <= 1:
      return None
    self.goal = 'sleep'
    return self.shelter()

  def do_night(self):
    """Mine deep inside a mountain, or else stay sealed in and sleep."""
    inv = self.inv
    if not (self.night() or self.besieged()):
      if self.phase() < DIVE:
        return None
      action = self.t >= self.nodive and self.dive()
      if not action and self.phase() >= WARY and 'zombie' in (
          self.objs.values()) and (
              self.shallow()[self.pos // N, self.pos % N]):
        action = self.hide()
      return action or None
    if min(inv['food'], inv['drink']) == 0 and (
        self.dawn() / 16 > inv['health'] - 2) and self.nofood != self.t:
      self.nofood = self.t
      return None
    if inv['energy'] <= TIRED or inv['health'] <= 3:
      self.tired = True
    elif inv['energy'] >= 8 and inv['health'] >= 5:
      self.tired = False
    if not self.tired and self.t >= self.nodive:
      action = self.dive()
      if action:
        return action
      self.nodive = self.t + 40
    return self.hide()

  def besieged(self):
    """Zombies outlast the night for a while; do not walk out to them."""
    p = self.phase()
    crowd = sum(
        o == 'zombie' and l1(c, self.pos) <= 6 for c, o in self.objs.items())
    return (p >= DAWN or p < STAY and self.t >= 300) and (
        crowd > (self.inv['health'] >= BRAVE)) and (
            self.region(self.pos, limit=40) is not None)

  def hide(self):
    """Stay sealed inside rock, sleep, and mine without opening it."""
    inv = self.inv
    inside = self.region(self.pos, limit=40)
    if inside is None:
      self.goal = 'shelter'
      return self.shelter() or self.progress()
    self.goal = 'night block'
    front = self.front()
    if inv['drink'] >= 9:
      self.drinking = False
    elif inv['drink'] <= 3 or any(
        self.mat[self.pos + d] == 'water' for d in DELTA):
      self.drinking = True
    if self.drinking:
      self.sealed = inside
      found = self.water(6)
      if found:
        self.goal = 'night drink'
        return found[1]
      self.sealed = None
      self.drinking = False
    if inv['stone']:
      for d in self.shot_from():
        n = self.pos + DELTA[d]
        if n in self.objs:
          continue
        if self.mat[n] == 'water' or (d == self.dir and self.mat[n] in WALK):
          if d == self.dir and n == self.dug:
            self.banned[n] = self.t + 200
          return 'place_stone' if d == self.dir else MOVES[d]
        if n in inside and d != self.dir and self.plugs < 12:
          self.plugs += 1
          return MOVES[d]  # Step up to the gap to close it.
    if not self.shot_from():
      self.plugs = 0
    self.sealed = inside
    self.goal = 'night trim'
    if len(inside) > 7 and inv['stone']:
      action = self.trim(inside)
      if action:
        return action
    if inv['energy'] <= 5 or (inv['health'] <= 4 and inv['energy'] < 9):
      self.goal = 'night sleep'
      return 'sleep'
    action = self.progress()
    if action:
      if action != 'do' or self.kinds()[front] == DIG or (
          self.mat[front] == 'water'):
        if action == 'do':
          self.dug = front
        return action
    self.goal = 'night rest'
    return 'sleep' if inv['energy'] < 9 else 'noop'

  def dive(self):
    """Mine inside a mountain, away from all grass, while it is dark."""
    inv = self.inv
    if not inv['stone_pickaxe'] or inv['health'] <= 3 or (
        inv['energy'] <= TIRED) or min(inv['food'], inv['drink']) <= 0 or (
            {'collect_diamond', 'make_iron_sword'} <= self.done):
      return None
    shallow = self.shallow()
    if shallow[self.pos // N, self.pos % N]:
      rock = np.array([m in MOUNTAIN for m in self.mat]).reshape((N, N))
      room = box(rock & ~shallow, 3, 3)
      cells = np.flatnonzero(((room >= 25) & rock & ~shallow).ravel())
      found = cells.size and self.search(
          self.standing([int(c) for c in cells]), 45)
      if found:
        self.goal = 'dive'
      return found and found[1]
    self.deep = True
    if inv['drink'] <= 5 or self.drinking and inv['drink'] < 9:
      self.drinking = True
      found = self.water(20)
      if found:
        self.goal = 'deep drink'
        return found[1]
      self.drinking = False
    action = self.progress()
    self.deep = False
    if action:
      self.goal = 'deep ' + self.goal
    return action

  def trim(self, inside):
    """Closes the tunnel behind, so that nothing can appear inside it."""
    goals = {}
    for c in inside:
      if l1(c, self.pos) <= 3:
        for d in range(4):
          n = c + DELTA[d]
          if n in inside and n not in self.objs:
            rest = self.region(c, n, 40)
            if rest is not None and len(rest) <= 4:
              goals[c * 4 + d] = len(rest) == 1
    found = self.search(goals, 12)
    return found and (found[1] or 'place_stone')

  def front(self):
    return self.pos + DELTA[self.dir]

  def fight(self):
    options = []
    for d in range(4):
      obj = self.objs.get(self.pos + DELTA[d])
      if obj in ('zombie', 'skeleton'):
        options.append((d != self.dir, d))
    if options:
      self.goal = 'fight'
      turn, d = min(options)
      return MOVES[d] if turn else 'do'
    # Zombies walk in straight lines, so one stone in the way stalls them.
    front = self.front()
    if self.inv['stone'] >= 2 and 'defeat_zombie' in self.done and (
        self.t - self.blocked_at > 6 and self.mat[front] in WALK
        and front not in self.objs):
      for k in (2, 3):
        cell = self.pos + DELTA[self.dir] * k
        if self.objs.get(cell) == 'zombie':
          self.goal = 'block'
          self.blocked_at = self.t
          return 'place_stone'
        if self.mat[cell] not in WALK:
          break
    # In a corridor there is no way around an arrow, so wall it off early.
    for cell, d in self.arrows():
      if cell == self.pos - 2 * DELTA[d] and d == BACK[self.dir] and (
          self.inv['stone'] and self.mat[front] in WALK
          and front not in self.objs and not self.sidestep()):
        self.goal = 'dodge'
        return 'place_stone'
    return None

  def arrows(self):
    """Position and flight direction of each visible arrow."""
    ways = ('left', 'right', 'up', 'down')
    return [
        (c, ways.index(o.split('-')[1]))
        for c, o in self.objs.items() if o.startswith('arrow')]

  def sidestep(self, avoid=()):
    for d in sorted(range(4), key=lambda d: d // 2 == self.dir // 2):
      n = self.pos + DELTA[d]
      if self.mat[n] in WALK and n not in self.objs and n not in avoid:
        return MOVES[d]
    return None

  def _guard(self, action):
    """Never stand where an arrow lands on this step."""
    hits = {c + DELTA[d] for c, d in self.arrows()}
    if not hits:
      return action
    end = self.pos
    if action in MOVES:
      n = self.pos + DELTA[MOVES.index(action)]
      if self.mat[n] in WALK and n not in self.objs:
        end = n
    if end not in hits:
      return action
    if self.pos not in hits:
      return 'noop'
    return self.sidestep(hits) or action

  def water(self, limit):
    return self.interact(self.known('water'), 'do', limit)

  def beef(self, limit):
    cows = [c for c, t in self.cows.items() if self.t - t < 3000]
    return self.interact(cows, 'do', limit)

  # Shelter

  def region(self, cell, blocked=None, limit=4):
    """Cells reachable by monsters from here, or None if there are many."""
    seen, stack = {cell}, [cell]
    while stack:
      c = stack.pop()
      for d in DELTA:
        n = c + d
        if n in seen or n == blocked:
          continue
        m = self.mat[n]
        if m is None:
          return None
        if m in WALK:
          if self.objs.get(n) in PLANTS:
            continue
          if self.objs.get(n) in ('zombie', 'skeleton'):
            return None
          seen.add(n)
          stack.append(n)
          if len(seen) > limit:
            return None
    return seen

  def enclosed(self, cell):
    return self.region(cell) is not None

  def shot_from(self):
    """Directions from which an arrow could reach the current cell."""
    inside = self.region(self.pos) or {self.pos}
    result = []
    for d in range(4):
      for k in range(1, 7):
        cell = self.pos + DELTA[d] * k
        mat = self.mat[cell]
        if mat in SOLID or self.objs.get(cell) in PLANTS:
          break
        if mat in ('water', 'lava') or cell in inside:
          continue
        result.append(d)
        break
    return result

  def shelter(self):
    if self.enclosed(self.pos):
      if self.inv['stone']:
        for d in self.shot_from():
          n = self.pos + DELTA[d]
          if self.mat[n] in ('water',) + WALK and n not in self.objs:
            if d == self.dir:
              return 'place_stone'
            if self.mat[n] == 'water':
              return MOVES[d]
      if self.inv['drink'] < 9:
        found = self.water(5)
        if found:
          return found[1]
      return 'sleep' if self.inv['energy'] < 9 else 'noop'
    if not self.inv['wood_pickaxe']:
      return None
    front = self.front()
    if self.inv['stone'] and self.mat[front] in WALK and (
        front not in self.objs) and (
            self.region(self.pos, front) is not None):
      return 'place_stone'
    if not self.site or self.t > self.site[3] or (
        self.site_cost(*self.site[:3]) is None):
      self.site = self.find_site()
    if not self.site:
      if self.inv['stone'] < 7:
        found = self.interact(self.known('stone'), 'do')
        return found and found[1]
      return None
    near, far, d, _ = self.site
    walls = self.sides(near, far, d)
    kinds = self.kinds()
    for c in walls + [far + DELTA[d]]:
      if self.mat[c] not in WALK and kinds[c] != LAVA:
        kinds[c] = WALL
    sides = [c for c in walls if self.mat[c] in WALK]
    if sides:
      found = self.interact(sides, 'place_stone', kinds=kinds)
      if not found:
        self.site = None
      return found and found[1]
    if self.pos == far and self.dir == d:
      if self.mat[front] in WALK:
        return 'place_stone' if front not in self.objs else 'noop'
      return MOVES[BACK[d]]
    found = self.search({far * 4 + d: 0}, kinds=kinds)
    if not found:
      self.site = None
    return found and found[1]

  def sides(self, near, far, d):
    s = 2 if d < 2 else 0
    return [c + DELTA[k] for c in (near, far) for k in (s, s + 1)]

  def site_cost(self, near, far, d):
    """Steps needed to turn a two-cell corridor into a closed shelter."""
    mat, cost = self.mat, 2
    for c in (near, far):
      m = mat[c]
      if m in WALK:
        if c in self.objs:
          return None
      elif m in ('stone', 'coal', 'tree'):
        cost += 1
      elif m == 'water' and self.inv['stone'] >= 2:
        cost += 2
      else:
        return None
    opens, wet = 0, False
    front = far + DELTA[d]
    for c in self.sides(near, far, d) + [front]:
      m = mat[c]
      if m is None or m == 'lava' or c in self.objs:
        return None
      if m in WALK:
        opens += 1
        cost += 1 if c == front else 5
      wet = wet or m == 'water'
    if mat[near - DELTA[d]] in (None, 'lava'):
      return None
    if opens + 1 > self.inv['stone']:
      return None
    if wet:
      cost -= 9 - self.inv['drink']
    if self.inv['stone_pickaxe'] and 'collect_diamond' not in self.done:
      x, y = near // N, near % N
      rock = sum(
          self.mat[i * N + max(0, y - 2): i * N + y + 3].count('stone')
          for i in range(max(0, x - 2), min(N, x + 3)))
      cost -= rock // 2
    return cost

  def find_site(self):
    px, py = self.pos // N, self.pos % N
    crops = self.crops()
    young = [c for c in self.farms if l1(c, self.pos) < 30]
    best = None
    for radius in (7, 16):
      for x in range(max(1, px - radius), min(64, px + radius) + 1):
        for y in range(max(1, py - radius), min(64, py + radius) + 1):
          near = x * N + y
          if self.mat[near] not in (
              'grass', 'sand', 'path', 'stone', 'coal', 'water'):
            continue
          if any(l1(near, c) <= 3 for c in crops):
            continue
          away = l1(near, self.pos)
          if young and 'eat_plant' not in self.done:
            away += max(0, min(l1(near, c) for c in young) - NEARFARM)
          if best and away >= best[0]:
            continue
          for d in range(4):
            cost = self.site_cost(near, near + DELTA[d], d)
            if cost is not None and (best is None or cost + away < best[0]):
              best = (cost + away, near, near + DELTA[d], d)
      if best:
        break
    return best and (best[1], best[2], best[3], self.t + 60)

  # Goals

  def progress(self):
    inv, done = self.inv, self.done
    night = self.night() and inv['wood_pickaxe']
    if not night:
      action = self.farming()
      if action:
        return action
    if not inv['wood_pickaxe'] or not inv['wood_sword']:
      return self.first_tools()
    if not inv['stone_pickaxe'] or not inv['stone_sword']:
      return self.stone_tools()
    if inv['stone'] >= 9:
      self.stocking = False
    elif inv['stone'] < 5:
      self.stocking = True
    if self.stocking and not (self.indoors() and inv['stone'] >= 3):
      found = self.interact(self.known('stone', 3), 'do', 4)
      if found:
        self.goal = 'stock stone'
        return found[1]
    if 'place_stone' not in done and inv['stone']:
      front = self.front()
      if self.mat[front] in WALK and front not in self.objs:
        self.goal = 'place stone'
        return 'place_stone'
    if 'place_furnace' not in done:
      action = self.place_furnace()
      if action:
        return action
    if not inv['iron_pickaxe'] or not inv['iron_sword']:
      return self.iron_tools()
    if 'collect_diamond' not in done:
      action = self.gather('diamond', 1, 'diamond')
      if action:
        return action
    if 'wake_up' not in done and inv['energy'] < 9 and not self.indoors():
      self.goal = 'nap'
      action = self.shelter()
      if action:
        return action
    if self.indoors():
      self.goal = 'night explore'
      return self.explore('diamond')
    if 'defeat_skeleton' not in done:
      return self.hunt_skeleton()
    if 'defeat_zombie' not in done:
      return self.hunt_zombie()
    if self.indoors():
      return None
    if 'eat_plant' not in done:
      return self.wait_farm()
    if 'eat_cow' not in done:
      self.goal = 'search cow'
      return self.explore('cow')
    self.goal = 'finished'
    return self.explore('diamond') or self.shelter()

  def indoors(self):
    return self.sealed is not None or self.deep

  def gather(self, mat, amount, prior=None):
    if self.inv[self.item(mat)] >= amount:
      return None
    if mat == 'tree' and self.indoors():
      return None
    self.goal = 'gather ' + mat
    found = self.interact(self.known(mat), 'do')
    if found:
      return found[1]
    self.goal = 'search ' + mat
    return self.explore(prior or mat)

  def item(self, mat):
    return {'tree': 'wood'}.get(mat, mat)

  def spot_near(self, mats):
    """Standing cells from which all given materials count as nearby."""
    cells = None
    for mat in mats:
      near = set()
      for c in self.known(mat):
        for dx in (-1, 0, 1):
          for dy in (-1, 0, 1):
            near.add(c + dx * N + dy)
      cells = near if cells is None else cells & near
    return {
        c for c in cells or () if self.mat[c] in WALK + ('stone', 'tree')}

  def make_at(self, mats, action, limit=400):
    found = self.search(self.standing(self.spot_near(mats)), limit)
    if not found:
      return None
    return found[0], found[1] or action

  def place(self, action, stand=None):
    goals = {}
    px, py = self.pos // N, self.pos % N
    cells = stand if stand is not None else [
        x * N + y for x in range(max(1, px - 5), min(64, px + 5) + 1)
        for y in range(max(1, py - 5), min(64, py + 5) + 1)]
    for c in cells:
      for d in range(4):
        n = c + DELTA[d]
        if self.mat[n] in WALK and n not in self.objs:
          goals[c * 4 + d] = 0
    found = self.search(goals, 60)
    return found and (found[1] or action)

  def first_tools(self):
    inv = self.inv
    found = self.make_at(
        ['table'], 'make_wood_sword' if inv['wood_pickaxe']
        else 'make_wood_pickaxe', 40)
    if found and inv['wood']:
      self.goal = 'wood tools'
      return found[1]
    if found:
      return self.gather('tree', 1)
    stones = self.known('stone')
    if inv['wood'] >= 4 and not self.known('table'):
      self.goal = 'early table'
      return self.place('place_table')
    trees = self.interact(self.known('tree'), 'do', 12)
    if inv['wood'] < 9 and (trees or inv['wood'] < 6):
      return self.gather('tree', 9)
    self.goal = 'place table'
    if not stones:
      return self.explore('stone')
    near = self.search(self.facing(stones))
    if near and near[0] > 3 and near[1]:
      return near[1]
    return self.place('place_table')

  def stone_tools(self):
    inv = self.inv
    if 'place_table' not in self.done and not self.known('table'):
      return self.first_tools()
    need = (not inv['stone_pickaxe']) + (not inv['stone_sword'])
    if inv['wood'] < need:
      return self.gather('tree', need)
    if inv['stone'] < need:
      return self.gather('stone', need)
    self.goal = 'stone tools'
    name = 'sword' if inv['stone_pickaxe'] else 'pickaxe'
    found = self.make_at(['table'], 'make_stone_' + name)
    if found and (found[0] <= 20 or inv['wood'] < need + 2):
      return found[1]
    if inv['wood'] >= need + 2:
      return self.build('place_table')
    return self.gather('tree', 9)

  def build(self, action, stand=None):
    """Places a table or furnace, making room for it inside a shelter."""
    result = self.place(action, stand)
    if not result and self.indoors():
      found = self.interact(self.known('stone', 3), 'do', 8)
      result = found and found[1]
    return result

  def place_furnace(self):
    if self.inv['stone'] < 4:
      return self.gather('stone', 4)
    self.goal = 'place furnace'
    table = self.make_at(['table'], '', 10)
    action = table and self.place('place_furnace', self.spot_near(['table']))
    return action or self.build('place_furnace')

  def iron_tools(self):
    inv = self.inv
    need = (not inv['iron_pickaxe']) + (not inv['iron_sword'])
    ready = min(inv['iron'], inv['coal'], inv['wood'], need)
    if ready:
      station = self.make_at(['table', 'furnace'], '', 60)
      afford = inv['wood'] >= need + 2 and inv['stone'] >= 4
      if station and station[0] <= (
          12 if afford else 40 if ready == need else 20):
        self.goal = 'iron tools'
        name = 'sword' if inv['iron_pickaxe'] else 'pickaxe'
        return station[1] or 'make_iron_' + name
      tables = self.make_at(['table'], '', 12)
      if tables or inv['wood'] >= need + 2:
        self.goal = 'new station'
        if inv['stone'] < 4:
          action = self.gather('stone', 5)
        elif not tables:
          action = self.build('place_table')
        else:
          action = self.build('place_furnace', self.spot_near(['table']))
        if action:
          return action
    if inv['coal'] < need:
      return self.gather('coal', need, 'iron')
    if inv['iron'] < need:
      return self.gather('iron', need, 'iron')
    if inv['wood'] < need + 2:
      action = self.gather('tree', need + 2)
      if action:
        return action
    self.goal = 'iron tools'
    station = self.make_at(['table', 'furnace'], '')
    if station:
      return station[1]
    return None

  def hunt_skeleton(self):
    self.goal = 'hunt skeleton'
    if self.inv['health'] <= 5:
      action = self.shelter()
      if action:
        return action
    seen = [c for c, t in self.skeletons.items() if self.t - t < 400]
    found = self.interact(seen, 'do')
    if found:
      return found[1]
    return self.explore('skeleton')

  def hunt_zombie(self):
    self.goal = 'hunt zombie'
    if self.inv['health'] <= 5:
      action = self.shelter()
      if action:
        return action
    seen = [c for c, o in self.objs.items() if o == 'zombie']
    found = self.interact(seen, 'do')
    if found:
      return found[1]
    return self.explore('cow')

  # Farming

  def harvest(self, limit):
    best = None
    for cell, farm in self.farms.items():
      if farm['ripe'] or farm['age'] > 301:
        found = self.interact([cell], 'do', limit, self.kinds(use_farm=cell))
        if found and (best is None or found[0] < best[0]):
          best = found + (cell,)
    if not best:
      return None
    self.goal = 'eat plant'
    farm = self.farms[best[2]]
    if self.front() == best[2] and not farm['ripe']:
      if farm['age'] > 330:
        farm['age'] = 0
      return 'noop'
    return best[1]

  def farming(self):
    inv, done = self.inv, self.done
    if 'eat_plant' not in done:
      action = self.harvest(250)
      if action:
        return action
    else:
      return None
    # Repair fences.
    for cell in self.farms:
      opens = self.openings(cell)
      if opens and len(opens) <= inv['stone'] and l1(cell, self.pos) <= 12:
        action = self.fence(opens)
        if action:
          return action
    # Plant.
    if inv['sapling'] and 'place_plant' not in done and (
        self.t >= FIRST and not self.plan or inv['health'] <= 4):
      self.goal = 'first plant'
      grass = [c for c in self.known('grass', 8) if c not in self.objs]
      found = self.interact(grass, 'place_plant')
      if found:
        return found[1]
    close = sum(l1(c, self.pos) <= (
        FARM_RANGE - 6 if self.t - self.picked <= 2 else FARM_RANGE)
        for c in self.farms)
    ready = inv['stone'] >= 3 and (
        'make_stone_sword' in done or self.t >= FARM_FROM)
    if close or self.phase() >= FARM_UNTIL:
      return None
    if not inv['sapling']:
      if 'collect_sapling' in done and not ready:
        return None
      # Once started, keep going, or the walk there and back is wasted.
      picking = self.t - self.picked <= 2
      near = [c for c in self.known('grass', 9) if c not in self.objs]
      found = self.interact(near, 'do', 14 if picking else 5)
      if found:
        self.goal = 'sapling'
        self.picked = self.t
        return found[1]
      return None
    if not ready:
      return None
    if self.t < self.nofarm:
      return None
    if self.plan and (
        self.mat[self.plan[0]] != 'grass' or self.t > self.plan[2]):
      self.plan = None
    if not self.plan:
      site = self.farm_site()
      if site is None:
        return None
      self.plan = site + (self.t + 60,)
    self.goal = 'build farm'
    cell, door, _ = self.plan
    opens = [c for c in self.openings(cell) if c != door]
    if opens:
      action = self.fence(opens)
    else:
      action = self.interact([cell], 'place_plant')
      action = action and action[1]
    if not action:
      self.plan = None
      self.nofarm = self.t + 40
    return action

  def openings(self, cell):
    return [cell + d for d in DELTA if self.mat[cell + d] in WALK]

  def fence(self, cells):
    self.goal = 'fence'
    cells = [c for c in cells if c not in self.objs]
    found = self.interact(cells, 'place_stone')
    return found and found[1]

  def farm_site(self):
    """A grass cell plus the side from which it will be planted."""
    best = None
    for cell in self.known('grass', 12):
      if cell in self.objs or cell == self.pos:
        continue
      around = [self.mat[cell + d] for d in DELTA]
      if None in around or 'lava' in around:
        continue
      opens = sum(m in WALK for m in around)
      if opens > self.inv['stone']:
        continue
      score = l1(cell, self.pos) + 5 * opens
      score += 4 * sum(l1(c, cell) <= 3 for c in self.objs)
      if best and score >= best[0]:
        continue
      for d in range(4):
        door, back = cell - DELTA[d], cell - 2 * DELTA[d]
        if self.mat[door] in WALK and self.mat[back] in WALK and (
            self.mat[back - DELTA[d]] in WALK):
          best = (score, cell, door)
          break
    return best and best[1:]

  def wait_farm(self):
    if not self.farms:
      self.goal = 'search grass'
      grass = [c for c in self.known('grass') if c not in self.objs]
      found = self.interact(grass, 'do')
      return found[1] if found else self.explore('grass')
    self.goal = 'wait farm'
    cell = max(self.farms, key=lambda c: (
        self.farms[c]['age'] - 2 * l1(c, self.pos)))
    if l1(self.pos, cell) > 12:
      cells = [
          cell + dx * N + dy for dx in range(-8, 9)
          for dy in range(-8, 9) if abs(dx) + abs(dy) <= 8]
      cells = [c for c in cells if 0 <= c < N * N and self.mat[c] in WALK]
      found = self.search(self.standing(cells))
      if found:
        return found[1]
    return self.shelter() or 'noop'

  # Exploration

  def explore(self, prior):
    if self.indoors() and prior not in ('stone', 'coal', 'iron', 'diamond'):
      return None
    roaming = prior in ('cow', 'skeleton')
    if self.target and self.target[1] == prior and (
        self.t < self.target_until) and self.pos != self.target[0]:
      if roaming or self.gain_at(self.target[0]) >= 3:
        found = self.search(self.standing([self.target[0]]))
        if found:
          return found[1]
    target = self.pick_view(prior)
    if target is None:
      return None
    self.target = (target, prior)
    self.target_until = self.t + 40
    found = self.search(self.standing([target]))
    return found and found[1]

  def gain_at(self, cell):
    x, y = cell // N, cell % N
    count = 0
    for i in range(max(1, x - 4), min(64, x + 4) + 1):
      row = self.mat[i * N + max(1, y - 3): i * N + min(64, y + 3) + 1]
      count += row.count(None)
    return count

  def pick_view(self, prior):
    mats = np.array([m or '' for m in self.mat]).reshape((N, N))
    known = mats != ''
    near_known = box(known, 5, 5) + 1

    def share(kinds):
      """Local share of these materials, used to guess unseen cells."""
      return (box(np.isin(mats, kinds), 5, 5) + 0.3) / near_known
    if prior in ('stone', 'iron', 'diamond', 'coal', 'skeleton'):
      weight = 0.15 + share(MOUNTAIN)
    elif prior in ('cow', 'grass', 'tree', 'zombie'):
      weight = 0.1 + share(('grass',))
    elif prior == 'water':
      weight = 0.2 + share(('water', 'sand')) + 0.3 * share(('grass',))
    else:
      weight = np.ones((N, N))
    value = ~known * weight
    if prior == 'cow':
      rate = 0.007 + 0.008 * max(0, 1 - self.t / 300)
      gain = 1 - np.exp(-box(rate * value + self.herd * known, 4, 3))
      cost = self.reach()
      score = gain / (cost + 8.0)
      score[cost >= 1e6] = 0
      score[self.pos // N, self.pos % N] = 0
      best = int(score.argmax())
      return best if score.flat[best] > 0 else None
    if prior in ('cow', 'skeleton'):
      # Animals and monsters come back, so stale areas are worth revisiting.
      home = 'grass' if prior == 'cow' else 'path'
      stale = np.clip((self.t - self.seen_at) / STALE, 0, 1).reshape((N, N))
      value = value + (mats == home) * stale * (
          0.4 if prior == 'cow' else 0.6)
    gain = box(value, 4, 3)
    cost = self.reach()
    score = gain / (cost + 8.0)
    score[cost >= 1e6] = 0
    score[self.pos // N, self.pos % N] = 0
    best = int(score.argmax())
    return best if score.flat[best] > 0 else None

  def reach(self):
    kinds = self.kinds()
    price = {FREE: 1, DIG: 2, UNKNOWN: 2, WATER: BRIDGE}
    if not self.can_bridge:
      del price[WATER]
    extra = self.penalties()
    cost = np.full(N * N, 1e6)
    buckets = [[self.pos]]
    done = set()
    g = 0
    while g < len(buckets):
      for cell in buckets[g]:
        if cell in done:
          continue
        done.add(cell)
        cost[cell] = g
        for d in DELTA:
          n = cell + d
          step = price.get(kinds[n])
          if step is None or n in done:
            continue
          total = g + step + extra.get(n, 0)
          while len(buckets) <= total:
            buckets.append([])
          buckets[total].append(n)
      g += 1
    return cost.reshape((N, N))


def box(values, rx, ry):
  """Sum over a (2 rx + 1) by (2 ry + 1) window."""
  pad = np.pad(values.astype(np.float64), ((rx + 1, rx), (ry + 1, ry)))
  total = pad.cumsum(0).cumsum(1)
  a, b = 2 * rx + 1, 2 * ry + 1
  return total[a:, b:] - total[:-a, b:] - total[a:, :-b] + total[:-a, :-b]
