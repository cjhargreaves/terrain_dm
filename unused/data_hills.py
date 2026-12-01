import math
import random
import numpy as np
import matplotlib.pyplot as plt


# SIZE 32x32
# NUM_HILLS how many peaks
# NUM_MAPS how many heightmaps
SIZE = 128
NUM_HILLS = 4
NUM_MAPS = 12



def make_heightmap():
    """
    height - empty grid, starts at 0
    center_x, center_y - random center of each hill
    peak - how tall the hill is at its center
    radius - distance where the hill drops to half, as a fraction of SIZE
    strength_1..3 - how much each sine wave pushes the edge in and out
    twist_1..3 - random rotation of each sine wave
    angle - direction of the cell from the center
    radius_here - radius in that direction
    width - radius_here squared, controls how wide a hill is
    distance_squared - distance from the cell to the center, squared
    height[x][y] - height of that cell
    """
    height = np.zeros((SIZE, SIZE))
    for i in range(NUM_HILLS):
        center_x = random.uniform(0, SIZE)
        center_y = random.uniform(0, SIZE)
        peak = random.uniform(1, 10)
        radius = random.uniform(0.10, 0.25) * SIZE

        
        strength_1 = random.uniform(0, 0.15)
        strength_2 = random.uniform(0, 0.15)
        strength_3 = random.uniform(0, 0.15)
        twist_1 = random.uniform(0, 2 * math.pi)
        twist_2 = random.uniform(0, 2 * math.pi)
        twist_3 = random.uniform(0, 2 * math.pi)

        for x in range(SIZE):
            for y in range(SIZE):
                angle = math.atan2(y - center_y, x - center_x)
                radius_here = radius * (1
                    + strength_1 * math.sin(2 * angle + twist_1)
                    + strength_2 * math.sin(3 * angle + twist_2)
                    + strength_3 * math.sin(5 * angle + twist_3))
                width = radius_here ** 2
                distance_squared = (x - center_x) ** 2 + (y - center_y) ** 2
                height[x][y] = max(height[x][y], peak * 0.5 ** (distance_squared / width))
    return height


maps = []
for n in range(NUM_MAPS):
    maps.append(make_heightmap())

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, heightmap in zip(axes.flat, maps):
    ax.imshow(heightmap, cmap="terrain")
    ax.axis("off")
plt.savefig("heightmaps.png")
plt.show()
