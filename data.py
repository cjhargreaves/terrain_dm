import math
import random
import numpy as np
import matplotlib.pyplot as plt

SIZE = 128
CELLS = 4
NUM_MAPS = 8

# random gradient in a random direction
def random_gradient():
    angle = random.uniform(0, 2 * math.pi)
    return (math.cos(angle), math.sin(angle))


# gives every corner of the grid an arrow (gradient)
def make_gradients(cells):
    gradients = []
    for corner_x in range(cells + 1):
        column = []
        for corner_y in range(cells + 1):
            column.append(random_gradient())
        gradients.append(column)
    return gradients


def fade(amount):
    return 6 * amount ** 5 - 15 * amount ** 4 + 10 * amount ** 3


def blend(start, end, amount):
    return start + amount * (end - start)

# measure of how much a corner pushes height up or down
def corner_influence(gradients, corner_x, corner_y, x, y):
    gradient_x, gradient_y = gradients[corner_x][corner_y]
    offset_x = x - corner_x
    offset_y = y - corner_y
    return gradient_x * offset_x + gradient_y * offset_y


def perlin(gradients, x, y):
    left = int(x)
    top = int(y)
    right = left + 1
    bottom = top + 1

    top_left = corner_influence(gradients, left, top, x, y)
    top_right = corner_influence(gradients, right, top, x, y)
    bottom_left = corner_influence(gradients, left, bottom, x, y)
    bottom_right = corner_influence(gradients, right, bottom, x, y)

    amount_x = fade(x - left)
    amount_y = fade(y - top)

    top_row = blend(top_left, top_right, amount_x)
    bottom_row = blend(bottom_left, bottom_right, amount_x)
    return blend(top_row, bottom_row, amount_y)


def make_heightmaps():
    gradients = make_gradients(CELLS)
    height = np.zeros((SIZE, SIZE))
    for x in range(SIZE):
        for y in range(SIZE):
            sample_x = x / SIZE * CELLS
            sample_y = y / SIZE * CELLS
            height[x][y] = perlin(gradients, sample_x, sample_y)
    return height


if __name__ == "__main__":
    maps = []
    for n in range(NUM_MAPS):
        maps.append(make_heightmaps())

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, heightmap in zip(axes.flat, maps):
        ax.imshow(heightmap, cmap="terrain")
        ax.axis("off")
    plt.savefig("heightmaps.png")
