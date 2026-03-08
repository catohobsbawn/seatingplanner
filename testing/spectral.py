import numpy as np

# Regular mean for easier testing (make note when using in code)
def m(a, b):
    return (a+b)/2




# Define the size of the square matrix to be created
n = 3

# Create a zeroed n x n matrix G (representing directed graph)
G = np.zeros((n, n))

#TODO: Import the directed graph matrix G, using some kind of loop
G = np.array([[0,0.1,0.7],
             [0.8,0,0.9],
             [0.2,0.5,0]])




#NOTE: From here, program works flawlessly

# Define the harmonic mean function
def hm(a, b):
    return 2*a*b/(a+b)

# Initialise the undirected graph matrix W
W = np.zeros((n, n))

# Set the symmetric matrix W
for i in range(n):  # Iterating over rows
    for j in range(n):  # Iterating over columns
        if j != i:  # Ignore diags
            W[i, j] = hm(G[i,j], G[j,i])

# Initialise the degree matrix D
D = np.zeros((n, n))

# Set the degree matrix D
for i in range(n):  # Iterating over rows
    d = 0
    for j in range(n):  # Iterating over columns
        d += W[i,j]
    D[i,i] = d

# Caclulate the Laplacian matrix L
L = D - W

# Compute eigenvalues/vectors of L
eigenvalues, eigenvectors = np.linalg.eigh(L)

# Get the Fiendler vector (eigenvector of 2nd smallest eigenvalue)
fiendler_vector = eigenvectors[:, 1]

# Create an order for the nodes
order = np.argsort(fiendler_vector).tolist()

# Return, and pass W too
print(order)

