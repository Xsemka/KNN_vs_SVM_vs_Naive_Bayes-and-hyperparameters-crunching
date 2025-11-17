import numpy as np
import pandas as pd
import matplotlib as plt
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def addiction3(x, y, z, title):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(x, y, z)
    ax.plot(x, y, z)
    ax.title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    plt.show()


def corr_values(values, values_labels, title):
    plt.figure()
    for j in range(len(values)):
        for i in range(len(values[j])):
            plt.plot(range(len(values[j])), values[j], label=values_labels[j])

    plt.xlabel("n")
    plt.ylabel("Value")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

