import numpy as np
import time
rng = np.random.default_rng()

# Import n, order, and W
n = 30
# Basic test 3x3
# Runtime ≈ 4.055298273999142s
"""order = [1, 2, 0]
W = [[0, 0.17777778, 0.31111111],
     [0.17777778, 0, 0.64285714],
     [0.31111111, 0.64285714, 0]]"""

# 5x5 test
# Runtime ≈ 10.692449504998876s
"""W = [
  [0.0,        0.70725040, 0.61469797, 0.46230338, 0.42613254],
  [0.70725040, 0.0,        0.85641465, 0.34134921, 0.40245595],
  [0.61469797, 0.85641465, 0.0,        0.44328943, 0.70705611],
  [0.46230338, 0.34134921, 0.44328943, 0.0,        0.76239276],
  [0.42613254, 0.40245595, 0.70705611, 0.76239276, 0.0]
]
order = [3, 2, 1, 4, 0]"""

# 15x15 text
# Runtime ≈ 66.66801986900009s
"""W = [
    [0,    0.42, 0.15, 0.77, 0.33, 0.58, 0.21, 0.64, 0.09, 0.48, 0.71, 0.26, 0.54, 0.18, 0.60],
    [0.42, 0,    0.39, 0.12, 0.66, 0.44, 0.73, 0.25, 0.51, 0.34, 0.19, 0.62, 0.08, 0.57, 0.29],
    [0.15, 0.39, 0,    0.47, 0.22, 0.68, 0.31, 0.59, 0.41, 0.14, 0.52, 0.36, 0.74, 0.27, 0.10],
    [0.77, 0.12, 0.47, 0,    0.55, 0.23, 0.69, 0.38, 0.16, 0.61, 0.28, 0.50, 0.34, 0.72, 0.09],
    [0.33, 0.66, 0.22, 0.55, 0,    0.41, 0.18, 0.70, 0.45, 0.26, 0.63, 0.11, 0.57, 0.39, 0.24],
    [0.58, 0.44, 0.68, 0.23, 0.41, 0,    0.49, 0.32, 0.67, 0.20, 0.35, 0.75, 0.13, 0.54, 0.27],
    [0.21, 0.73, 0.31, 0.69, 0.18, 0.49, 0,    0.56, 0.24, 0.65, 0.42, 0.17, 0.60, 0.37, 0.52],
    [0.64, 0.25, 0.59, 0.38, 0.70, 0.32, 0.56, 0,    0.46, 0.29, 0.14, 0.68, 0.40, 0.22, 0.61],
    [0.09, 0.51, 0.41, 0.16, 0.45, 0.67, 0.24, 0.46, 0,    0.58, 0.33, 0.20, 0.72, 0.35, 0.27],
    [0.48, 0.34, 0.14, 0.61, 0.26, 0.20, 0.65, 0.29, 0.58, 0,    0.53, 0.39, 0.17, 0.74, 0.42],
    [0.71, 0.19, 0.52, 0.28, 0.63, 0.35, 0.42, 0.14, 0.33, 0.53, 0,    0.47, 0.66, 0.21, 0.59],
    [0.26, 0.62, 0.36, 0.50, 0.11, 0.75, 0.17, 0.68, 0.20, 0.39, 0.47, 0,    0.31, 0.55, 0.24],
    [0.54, 0.08, 0.74, 0.34, 0.57, 0.13, 0.60, 0.40, 0.72, 0.17, 0.66, 0.31, 0,    0.49, 0.23],
    [0.18, 0.57, 0.27, 0.72, 0.39, 0.54, 0.37, 0.22, 0.35, 0.74, 0.21, 0.55, 0.49, 0,    0.62],
    [0.60, 0.29, 0.10, 0.09, 0.24, 0.27, 0.52, 0.61, 0.27, 0.42, 0.59, 0.24, 0.23, 0.62, 0]
]
order = [7, 2, 11, 4, 0, 9, 14, 1, 6, 12, 3, 10, 5, 13, 8]"""

# 30x30 test
# Runtime ≈ 244.01454850899972s
W = [
[0,0.52,0.18,0.74,0.33,0.61,0.44,0.27,0.58,0.41,0.36,0.69,0.21,0.55,0.62,0.39,0.47,0.29,0.73,0.34,0.59,0.42,0.66,0.25,0.31,0.71,0.48,0.63,0.37,0.56],
[0.52,0,0.65,0.28,0.49,0.34,0.72,0.41,0.26,0.59,0.68,0.23,0.54,0.37,0.44,0.61,0.29,0.57,0.33,0.71,0.46,0.62,0.35,0.58,0.24,0.69,0.41,0.47,0.55,0.32],
[0.18,0.65,0,0.56,0.72,0.39,0.41,0.68,0.34,0.27,0.53,0.61,0.49,0.25,0.58,0.44,0.71,0.36,0.29,0.62,0.33,0.54,0.69,0.47,0.24,0.38,0.57,0.41,0.66,0.31],
[0.74,0.28,0.56,0,0.45,0.33,0.61,0.52,0.39,0.68,0.27,0.47,0.71,0.34,0.26,0.58,0.44,0.69,0.41,0.25,0.62,0.36,0.53,0.72,0.29,0.48,0.31,0.55,0.37,0.66],
[0.33,0.49,0.72,0.45,0,0.61,0.28,0.56,0.69,0.41,0.25,0.58,0.34,0.47,0.73,0.29,0.62,0.36,0.54,0.68,0.31,0.55,0.39,0.71,0.26,0.44,0.59,0.37,0.48,0.66],
[0.61,0.34,0.39,0.33,0.61,0,0.55,0.72,0.41,0.27,0.69,0.36,0.47,0.29,0.58,0.44,0.71,0.25,0.62,0.35,0.54,0.68,0.31,0.48,0.73,0.26,0.59,0.37,0.66,0.41],
[0.44,0.72,0.41,0.61,0.28,0.55,0,0.39,0.68,0.52,0.34,0.47,0.25,0.71,0.36,0.58,0.29,0.62,0.44,0.69,0.31,0.54,0.73,0.27,0.48,0.35,0.59,0.41,0.66,0.26],
[0.27,0.41,0.68,0.52,0.56,0.72,0.39,0,0.45,0.61,0.29,0.34,0.58,0.47,0.25,0.69,0.36,0.54,0.71,0.33,0.62,0.48,0.31,0.59,0.44,0.26,0.73,0.37,0.41,0.66],
[0.58,0.26,0.34,0.39,0.69,0.41,0.68,0.45,0,0.55,0.72,0.29,0.47,0.61,0.36,0.25,0.71,0.44,0.33,0.62,0.48,0.35,0.54,0.69,0.27,0.58,0.41,0.73,0.26,0.66],
[0.41,0.59,0.27,0.68,0.41,0.27,0.52,0.61,0.55,0,0.36,0.72,0.29,0.47,0.69,0.34,0.58,0.25,0.44,0.71,0.33,0.62,0.48,0.35,0.54,0.26,0.73,0.41,0.66,0.39],
[0.36,0.68,0.53,0.27,0.25,0.69,0.34,0.29,0.72,0.36,0,0.58,0.44,0.31,0.47,0.62,0.26,0.55,0.39,0.73,0.41,0.66,0.35,0.54,0.29,0.71,0.48,0.37,0.59,0.27],
[0.69,0.23,0.61,0.47,0.58,0.36,0.47,0.34,0.29,0.72,0.58,0,0.25,0.44,0.31,0.69,0.37,0.55,0.41,0.62,0.27,0.73,0.48,0.35,0.54,0.26,0.66,0.39,0.71,0.33],
[0.21,0.54,0.49,0.71,0.34,0.47,0.25,0.58,0.47,0.29,0.44,0.25,0,0.62,0.36,0.55,0.69,0.31,0.73,0.39,0.26,0.66,0.41,0.59,0.27,0.48,0.35,0.54,0.71,0.33],
[0.55,0.37,0.25,0.34,0.47,0.29,0.71,0.47,0.61,0.47,0.31,0.44,0.62,0,0.55,0.36,0.26,0.69,0.41,0.73,0.39,0.27,0.66,0.48,0.35,0.54,0.29,0.71,0.33,0.59],
[0.62,0.44,0.58,0.26,0.73,0.58,0.36,0.25,0.36,0.69,0.47,0.31,0.36,0.55,0,0.62,0.44,0.26,0.71,0.33,0.69,0.41,0.73,0.39,0.27,0.66,0.48,0.35,0.54,0.29],
[0.39,0.61,0.44,0.58,0.29,0.44,0.58,0.69,0.25,0.34,0.62,0.69,0.55,0.36,0.62,0,0.71,0.33,0.41,0.73,0.39,0.26,0.66,0.48,0.35,0.54,0.29,0.71,0.33,0.59],
[0.47,0.29,0.71,0.44,0.62,0.71,0.29,0.36,0.71,0.58,0.26,0.37,0.69,0.26,0.44,0.71,0,0.55,0.39,0.73,0.41,0.66,0.35,0.54,0.29,0.71,0.48,0.37,0.59,0.27],
[0.29,0.57,0.36,0.69,0.36,0.25,0.62,0.54,0.44,0.25,0.55,0.55,0.31,0.69,0.26,0.33,0.55,0,0.71,0.39,0.73,0.41,0.66,0.35,0.54,0.29,0.71,0.48,0.37,0.59],
[0.73,0.33,0.29,0.41,0.54,0.62,0.44,0.71,0.33,0.44,0.39,0.41,0.73,0.41,0.71,0.41,0.39,0.71,0,0.55,0.26,0.69,0.48,0.35,0.54,0.29,0.71,0.33,0.59,0.27],
[0.34,0.71,0.62,0.25,0.68,0.35,0.69,0.33,0.62,0.71,0.73,0.62,0.39,0.73,0.33,0.73,0.73,0.39,0.55,0,0.41,0.66,0.35,0.54,0.29,0.71,0.48,0.37,0.59,0.27],
[0.59,0.46,0.33,0.62,0.31,0.54,0.31,0.62,0.48,0.33,0.41,0.27,0.26,0.39,0.69,0.39,0.41,0.73,0.26,0.41,0,0.55,0.71,0.48,0.35,0.54,0.29,0.71,0.33,0.59],
[0.42,0.62,0.54,0.36,0.55,0.68,0.54,0.48,0.35,0.62,0.66,0.73,0.66,0.27,0.41,0.26,0.66,0.41,0.69,0.66,0.55,0,0.35,0.54,0.29,0.71,0.48,0.37,0.59,0.27],
[0.66,0.35,0.69,0.53,0.39,0.31,0.73,0.31,0.54,0.48,0.35,0.48,0.41,0.66,0.73,0.66,0.35,0.66,0.48,0.35,0.71,0.35,0,0.29,0.71,0.48,0.37,0.59,0.27,0.54],
[0.25,0.58,0.47,0.72,0.71,0.48,0.27,0.59,0.69,0.35,0.54,0.35,0.59,0.48,0.39,0.48,0.54,0.35,0.35,0.54,0.48,0.54,0.29,0,0.71,0.37,0.59,0.27,0.54,0.66],
[0.31,0.24,0.24,0.29,0.26,0.73,0.48,0.44,0.27,0.54,0.29,0.54,0.27,0.35,0.27,0.35,0.29,0.54,0.54,0.29,0.35,0.29,0.71,0.71,0,0.48,0.37,0.59,0.27,0.66],
[0.71,0.69,0.38,0.48,0.44,0.26,0.35,0.26,0.58,0.26,0.71,0.26,0.48,0.54,0.66,0.54,0.71,0.29,0.29,0.71,0.54,0.71,0.48,0.37,0.48,0,0.59,0.27,0.54,0.66],
[0.48,0.41,0.57,0.31,0.59,0.59,0.59,0.73,0.41,0.73,0.48,0.66,0.35,0.29,0.48,0.29,0.48,0.71,0.71,0.48,0.29,0.48,0.37,0.59,0.37,0.59,0,0.54,0.66,0.31],
[0.63,0.47,0.41,0.55,0.37,0.37,0.41,0.37,0.73,0.41,0.37,0.39,0.54,0.71,0.35,0.71,0.37,0.48,0.33,0.37,0.71,0.37,0.59,0.27,0.59,0.27,0.54,0,0.31,0.66],
[0.37,0.55,0.66,0.37,0.48,0.66,0.66,0.41,0.26,0.66,0.59,0.71,0.71,0.33,0.54,0.33,0.59,0.37,0.59,0.59,0.33,0.59,0.27,0.54,0.27,0.54,0.66,0.31,0,0.48],
[0.56,0.32,0.31,0.66,0.66,0.41,0.26,0.66,0.66,0.39,0.27,0.33,0.33,0.59,0.29,0.59,0.27,0.59,0.27,0.27,0.59,0.27,0.54,0.66,0.66,0.66,0.31,0.66,0.48,0]
]
order = [
 17,  3, 22,  8, 14,  1, 27,  5, 19, 10,
 24,  6,  0, 21, 11, 29,  4, 16,  2, 18,
 25,  9, 13, 26,  7, 20, 12, 28, 23, 15
]



# Annealing variables
alpha = 0.995 # Reccomended
Tmin = 1e-4 # Reccomended
iters = np.log(n + 2) # NOTE: using dynamic iters in main()
iter_scale = 1
p = 0.65 # Within [0.5, 0.8]
n_samples = 10000 # For T0 initialisation

# Move selection variables
Pr_aswap = 0.8
Pr_reversal = 0.2
#Pr_gswap = 0.1

pos = {}

def main():
    # NOTE: testing only
    start_time = time.perf_counter()
    print(f"Initial order: {order}")
    print()
    print("-------------------------")
    print()
    global E0, Emin, best_order
    # Main schedule
    update_pos()
    T0 = compute_T0()  # TODO: Check this produces an acceptable T0
    # NOTE: testing
    print(T0)
    E0 = compute_E0()
    Emin = E0
    best_order = order
    T = T0
    # Early stopping
    improved = False
    stall_count = 0
    stall_cutoff = 1000
    # Main loop
    while T > Tmin:
        dynamic_iters = int(iter_scale * iters * (10 - 9 * np.exp(5 * (T - T0))))
        for _ in range(dynamic_iters):
            x = rng.random()
            if x < Pr_aswap:
                improved = aswap(T)
            else:
                improved = reversal(T)
            # Removed gswap
            """elif x < Pr_aswap + Pr_reversal and n > 3:
                reversal(T)
            else:
                gswap(T)"""

        # Early cutoff
        if improved:
            stall_count = 0
        else:
            stall_count += 1
        if stall_count > stall_cutoff:
            break
        # Change T
        T *= alpha
        # NOTE: Testing/fun :)
        print(
            f"\rT = {T} | Best order = {best_order}",
            end="",
            flush=True
        )

    # NOTE: Testing only
    end_time = time.perf_counter()
    print()
    print()
    print("-------------------------")
    print()
    print(f"Total runtime: {end_time - start_time}s")
    print()
    print("-------------------------")
    print()
    print(f"Best order: {best_order}")
    print(f"Current working order: {order}")

# Update the inverse map where pos[i] is the position of the ith vertex in the order
def update_pos():
    # Iterate over each vertex (n vertices)
    for i in range(n):
        # Iterate over the order (n elements)
        for j in range(n):
            if order[j] == i:
                pos[i] = j


# T0 initialisation
def compute_T0():
    dE_list = []
    # Take samples
    for _ in range(n_samples):
        i = rng.integers(0, n - 1)
        u, v = order[i], order[i + 1]

        # Compute dE for this swap
        dE = 0
        for w in range(n):
            if w != i and w != i + 1:
                dE += W[u][w] * (abs(i + 1 - pos[w]) - abs(i - pos[w]))
                dE += W[v][w] * (abs(i - pos[w]) - abs(i + 1 - pos[w]))
        dE_list.append(abs(dE))

    # Find the mean dE for all samples
    T0 = -np.mean(dE_list) / np.log(p)
    T0_scaled = 0.5 + 0.4 * np.tanh(T0)
    return T0_scaled

# Compute the initial energy E0
# Runtime: very negligible
def compute_E0():
    E0 = 0
    # Iterate over all vertices
    for i in range(n):
        # Iterate over all remaining vertices
        for j in range(i + 1, n):
            E0 += W[i][j] * np.abs(pos[i] - pos[j])
    end_time = time.perf_counter()
    return E0


# OPTIMISE aswap
def aswap(T):
    # Declare globals
    global order, pos, E0, Emin, best_order

    # Create temporder
    temp_order = order.copy()

    # Choose two random adjacent vertices
    index = rng.integers(0, n - 1)
    v = order[index]
    u = order[index + 1]

    # Swap them in the temp order
    temp_order[index] = u
    temp_order[index + 1] = v

    # Create and initialise temppos
    temp_pos = pos.copy()
    temp_pos[u] = index
    temp_pos[v] = index + 1


    # Calculate dE
    # Calculate initial contribution from changed vertices
    iE = 0
    # Iterate over both swapped vertices
    for i in [u, v]:
        # Iterate over other vertices
        for j in range(n):
            iE += W[i][j] * np.abs(pos[i] - pos[j])

    # Calculate the new contribution from changed vertices
    fE = 0
    # Iterate over both swapped vertices
    for i in [u, v]:
        # Iterate over other vertices
        for j in range(n):
            fE += W[i][j] * np.abs(temp_pos[i] - temp_pos[j])

    # Update energy with this info
    dE = fE - iE
    E1 = E0 + dE


    # Accept better move
    if E1 < Emin:
        Emin = E1
        E0 = E1
        best_order = temp_order.copy()
        order = temp_order
        # Update pos
        pos = temp_pos
        # Return True (better arrangement found)
        return True
    # Accept worse move with probability dependant on dE (>0) and T
    elif rng.random() < np.exp(-dE / T):
        order = temp_order
        E0 = E1
        # Update pos
        pos = temp_pos
        # Return False (no better arrangement found)
        return False


# reversal
def reversal(T):
    # Assumed n > 3
    # Declare globals
    global order, pos, E0, Emin, best_order
    max_segment_length = 10

    # Create temporder and temppos
    temp_order = order.copy()
    temp_pos = pos.copy()

    # Choose a start index
    start_index = rng.integers(0, n-2)
    # Choose segment length
    segment_length = rng.integers(3, np.minimum(max_segment_length, n - start_index + 1))

    # Setup iterators
    ileft = start_index
    iright = start_index + segment_length - 1

    # Keep track of swapped vertices (for energy)
    swapped_vertices = order[start_index : start_index + segment_length]

    while ileft < iright:
        # Swap the position of the vertex
        temp_order[ileft], temp_order[iright] = temp_order[iright], temp_order[ileft]
        # Update temp_pos
        temp_pos[temp_order[ileft]] = ileft
        temp_pos[temp_order[iright]] = iright
        # Move ileft, iright
        ileft += 1
        iright -= 1


    # Calculate dE
    # Calculate initial contribution from changed vertices
    iE = 0
    # Iterate over all swapped vertices
    for i in swapped_vertices:
        # Iterate over other vertices
        for j in range(n):
            iE += W[i][j] * np.abs(pos[i] - pos[j])

    # Calculate the new contribution from changed vertices
    fE = 0
    # Iterate over all swapped vertices
    for i in swapped_vertices:
        # Iterate over other vertices
        for j in range(n):
            fE += W[i][j] * np.abs(temp_pos[i] - temp_pos[j])

    # Update energy with this info
    dE = fE - iE
    E1 = E0 + dE


    # Accept better move
    if E1 < Emin:
        Emin = E1
        E0 = E1
        best_order = temp_order.copy()
        order = temp_order
        # Update pos
        pos = temp_pos
        # Return True (better arrangement found)
        return True
    # Accept worse move with probability dependant on dE (>0) and T
    elif rng.random() < np.exp(-dE / T):
        order = temp_order
        E0 = E1
        # Update pos
        pos = temp_pos
        # Return False (no better arrangement found)
        return False

if __name__ == "__main__":
    main()
















# TODO: gswap #CURRENTLY UNUSED
def gswap(T):
    # Declare globals
    global order, pos, E0, Emin, best_order
    threshhold = 0.8

    # Create temporder
    temp_order = order.copy()



    # Choose a random vertex
    v = order[rng.integers(0, n)]

    candidate_vertices = []

    # Iterate over the row v
    for i in W[v]:
        # Condition for checking a vertex
        if W[v][i] / 1 >= threshhold:
            candidate_vertices.append(i)


    # v - u << Pi(v) - Pi(u)
    # Swap v closer to u in temporder




    # TODO: Calculate delta_E (copy from aswap)
    E1 = 0

    # Accept better move
    if E1 < Emin:
        Emin = E1
        best_order = temporder
        order = temporder
    # Accept worse move with probability dependant on dE (<0) and T
    elif rng.random() < np.exp(-dE / T):
        order = temp_order


# NOTE: Could abstract out the accept/reject move into another function as all three moves use it
# NOTE: Must organise code such that dependants will work
