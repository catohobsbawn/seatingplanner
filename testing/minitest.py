import numpy as np
rng = np.random.default_rng()

n = 7
order = ["A", "B", "C", "D", "E", "F", "G"]
temp_order = order.copy()

# Choose a start index
start_index = 1 #rng.integers(0, n-2)
# Choose segment length
segment_length = 5 #rng.integers(3, np.minimum(5, n - start_index + 1))

# Setup iterators
ileft = start_index
iright = start_index + segment_length - 1

# Swap the segment in temp_order
while ileft < iright:
    temp_order[ileft] = order[iright]
    temp_order[iright] = order[ileft]
    # Move ileft, iright
    ileft += 1
    iright -= 1

print(f"Actual: {temp_order}")
