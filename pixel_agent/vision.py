"""Reads a 64x64 Crafter frame back into tiles, objects and inventory.

Only the image and the number of steps taken so far are used. The step count
gives the daylight level, so the night filter can be modelled exactly and its
random noise solved for per pixel.
"""
import numpy as np

from crafter import constants
from crafter import engine

UNIT = 7
GRID = (9, 7)
MATS = list(constants.materials)
ITEMS = list(constants.items)
GROUND = ('grass', 'sand', 'path')
PLAYER = {
    'player-left': (-1, 0), 'player-right': (1, 0),
    'player-up': (0, -1), 'player-down': (0, 1)}
LUMA = np.array([299, 587, 114], np.float32) / 1000
TINT = np.array([0, 16, 64], np.float32)


def daylight(step):
  progress = (step / 300) % 1 + 0.3
  return 1 - np.abs(np.cos(np.pi * progress)) ** 3


class Frame:
  __slots__ = ('mats', 'objs', 'facing', 'inventory', 'sleeping', 'daylight')


class Vision:

  def __init__(self):
    tex = engine.Textures(constants.root / 'assets')
    self._build_tiles(tex)
    self._build_items(tex)
    shape = (GRID[0] * UNIT, GRID[1] * UNIT)
    xs, ys = np.meshgrid(
        np.linspace(-1, 1, shape[0]), np.linspace(-1, 1, shape[1]))
    vign = 1 - np.exp(-0.5 * (xs ** 2 + ys ** 2) / 0.25).T
    self._vign = self._tiles(vign[..., None].astype(np.float32))[..., 0]

  def _build_tiles(self, tex):
    size = (UNIT, UNIT)
    labels, images = [], []

    def add(mat, obj, base):
      image = np.zeros(size + (3,), np.uint8)
      engine._draw(image, np.array([0, 0]), base)
      if obj:
        engine._draw_alpha(image, np.array([0, 0]), tex.get(obj, size))
      labels.append((mat, obj))
      images.append(image)

    for mat in MATS:
      add(mat, None, tex.get(mat, size))
    add('void', None, np.full(size + (3,), 127, np.uint8))
    for mat in GROUND:
      for obj in ('zombie', 'cow', 'skeleton'):
        add(mat, obj, tex.get(mat, size))
    for mat in GROUND + ('water', 'lava'):
      for obj in ('arrow-left', 'arrow-right', 'arrow-up', 'arrow-down'):
        add(mat, obj, tex.get(mat, size))
    for obj in ('sapling', 'plant', 'plant-ripe'):
      if obj in tex._originals and obj != 'sapling':
        add('grass', obj, tex.get('grass', size))
    self._split = len(labels)
    for mat in GROUND:
      for obj in PLAYER:
        add(mat, obj, tex.get(mat, size))
    self._labels = labels
    temps = np.array(images, np.float32)
    self._temps = temps
    self._faded = 0.4 * temps + 0.6 * (temps @ LUMA)[..., None]

  def _build_items(self, tex):
    view = engine.ItemView(tex, [GRID[0], 2])
    self._item_temps = {}
    for index, item in enumerate(ITEMS):
      x, y = index % GRID[0] * UNIT, index // GRID[0] * UNIT
      temps = []
      for amount in range(10):
        inv = {k: (amount if k == item else 0) for k in ITEMS}
        canvas = view(inv, (UNIT, UNIT))
        temps.append(canvas[x: x + UNIT, y: y + UNIT].astype(np.int32))
      self._item_temps[item] = (x, y, np.array(temps))

  def _tiles(self, image):
    w, h, c = image.shape
    return image.reshape(
        (GRID[0], UNIT, GRID[1], UNIT, c)).transpose((0, 2, 1, 3, 4)).reshape(
            (GRID[0] * GRID[1], UNIT, UNIT, c))

  def read(self, obs, step):
    canvas = obs.transpose((1, 0, 2))
    local = canvas[:GRID[0] * UNIT, :GRID[1] * UNIT]
    out = Frame()
    out.daylight = daylight(step)
    out.inventory = self._inventory(canvas[:, GRID[1] * UNIT:])
    out.sleeping = bool((local[..., 0] == local[..., 1]).all())
    out.mats = out.objs = out.facing = None
    if out.sleeping:
      return out
    errors = self._errors(local, out.daylight)
    center = (GRID[0] // 2) * GRID[1] + GRID[1] // 2
    world, player = errors[:, :self._split], errors[center, self._split:]
    best = world.argmin(1)
    order = np.partition(world, 1, axis=1)
    sure = order[:, 1] - order[:, 0] > 60
    mats, objs = {}, {}
    for i, (b, ok) in enumerate(zip(best.tolist(), sure.tolist())):
      if i == center:
        continue
      pos = (i // GRID[1] - GRID[0] // 2, i % GRID[1] - GRID[1] // 2)
      mat, obj = self._labels[b]
      if ok:
        mats[pos] = mat
        if obj:
          objs[pos] = obj
    mat, obj = self._labels[self._split + int(player.argmin())]
    mats[(0, 0)] = mat
    out.mats, out.objs, out.facing = mats, objs, PLAYER[obj]
    return out

  def _errors(self, local, light):
    tiles = self._tiles(local).astype(np.float32)
    amount = max(0.0, 2 * (0.5 - light))
    if not amount:
      pred = light * self._temps + (1 - light) * 0.5 * (self._faded + TINT)
      a = tiles.reshape((len(tiles), -1))
      b = pred.reshape((len(pred), -1))
      return (a ** 2).sum(1)[:, None] - 2 * a @ b.T + (b ** 2).sum(1)[None]
    mask = (amount * self._vign)[:, None, :, :, None]
    fade = (1 - light) * 0.5
    pred = light * self._temps[None] + fade * (
        (1 - mask) * self._faded[None] + TINT)
    resid = tiles[:, None] - pred
    gain = np.maximum(fade * mask[..., 0], 1e-6)
    noise = np.clip(resid.mean(-1) / gain, 32, 127)
    resid -= (gain * noise)[..., None]
    return (resid ** 2).sum((2, 3, 4))

  def _inventory(self, canvas):
    result = {}
    for item, (x, y, temps) in self._item_temps.items():
      patch = canvas[x: x + UNIT, y: y + UNIT].astype(np.int32)
      result[item] = int(np.abs(temps - patch).sum((1, 2, 3)).argmin())
    return result
