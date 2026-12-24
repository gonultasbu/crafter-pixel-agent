"""Runs the published agent alone. Input: raw 64x64x3 images. Output: one byte per action. Nothing else goes in."""
import os, sys
repo, crafter_dir = sys.argv[1:3]
sys.path[:0] = [repo, crafter_dir]
out = os.fdopen(os.dup(1), 'wb', 0); os.dup2(2, 1)
inp = sys.stdin.buffer
import numpy as np
import crafter
def forbidden(*a, **k): raise RuntimeError('the player tried to create or simulate a world')
crafter.Env.__init__ = forbidden
crafter.engine.World.__init__ = forbidden
crafter.worldgen.generate_world = forbidden
from pixel_agent import agent
assert os.path.abspath(agent.__file__).startswith(os.path.abspath(repo)), agent.__file__
player = agent.Agent()
out.write(b'R')
while True:
    data = inp.read(64 * 64 * 3)
    if len(data) < 64 * 64 * 3: break
    out.write(bytes([int(player.act(np.frombuffer(data, np.uint8).reshape(64, 64, 3).copy()))]))
