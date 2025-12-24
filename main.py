import numpy as np


def cramer_method(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    D = np.linalg.det(A)
    if abs(D) < 1e-10:
        raise ValueError("Determinant is zero. System has no unique solution.")

    n = len(b)
    x = np.zeros(n)

    for i in range(n):
        Ai = A.copy()
        Ai[:, i] = b
        Di = np.linalg.det(Ai)
        x[i] = Di / D

    return x


def gaussian_elimination(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    for k in range(n - 1):
        max_row = np.argmax(abs(A[k:, k])) + k
        if max_row != k:
            A[[k, max_row]] = A[[max_row, k]]
            b[[k, max_row]] = b[[max_row, k]]

        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]

    return x


def gauss_jordan(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)

    Aug = np.hstack((A, b.reshape(-1, 1)))

    for i in range(n):
        max_row = np.argmax(abs(Aug[i:, i])) + i
        Aug[[i, max_row]] = Aug[[max_row, i]]

        pivot = Aug[i, i]
        if abs(pivot) < 1e-10:
            raise ValueError("Matrix is singular or nearly singular")
        Aug[i] = Aug[i] / pivot

        for j in range(n):
            if j != i:
                factor = Aug[j, i]
                Aug[j] -= factor * Aug[i]

    return Aug[:, -1]


def jacobi(A, b, x0, eps=1e-6, max_iter=3):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)
    n = len(b)

    for k in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i][i]

        print(f"Jacobi iteration {k + 1}: {x_new}")

        if np.linalg.norm(x_new - x) < eps:
            break
        x = x_new.copy()

    return x


def gauss_seidel(A, b, x0, eps=1e-6, max_iter=3):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)
    n = len(b)

    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b[i] - s1 - s2) / A[i][i]

        print(f"Gauss-Seidel iteration {k + 1}: {x}")

        if np.linalg.norm(x - x_old) < eps:
            break

    return x


def relaxation_method(A, b, x0, omega=1.2, eps=1e-6, max_iter=3):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)
    n = len(b)

    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_old[j] for j in range(i + 1, n))
            x_gs = (b[i] - s1 - s2) / A[i][i]
            x[i] = (1 - omega) * x_old[i] + omega * x_gs

        print(f"Relaxation iteration {k + 1}: {x}")

        if np.linalg.norm(x - x_old) < eps:
            break

    return x


def is_diagonally_dominant(A):
    A = np.array(A, dtype=float)
    n = len(A)

    for i in range(n):
        diag = abs(A[i, i])
        row_sum = sum(abs(A[i, j]) for j in range(n) if j != i)
        if diag <= row_sum:
            return False
    return True


# Test 1: 2x2 system
print("=" * 100)
print("TEST 1: 2x2 System")

A1 = [[3, -2],
      [1, 4]]
b1 = [5, 11]
print(f"Cramer: {cramer_method(A1, b1)}")

# Test 2: 3x3 system
print("\n" + "=" * 100)
print("TEST 2: 3x3 System (from lecture)")

A2 = [[1, 2, 1],
      [0, 2, 5],
      [3, 4, 1]]
b2 = [4, 6, 7]
print(f"Gaussian: {gaussian_elimination(A2, b2)}")

# Test 3: Gauss-Jordan
print("\n" + "=" * 100)
print("TEST 3: Gauss-Jordan")

A3 = [[1, 1, 1],
      [2, -3, 4],
      [3, 4, 5]]
b3 = [9, 13, 40]
print(f"Gauss-Jordan: {gauss_jordan(A3, b3)}")

# Test 4: Iterative methods
print("\n" + "=" * 100)
print("TEST 4: Iterative Methods Comparison")

A4 = [[4, 1, 1],
      [1, 5, 2],
      [1, 2, 6]]
b4 = [7, 10, 14]

if is_diagonally_dominant(A4):
    print("Matrix is diagonally dominant")
else:
    print("Warning: Matrix is NOT diagonally dominant")

print("\nJacobi method (3 iterations):")
jacobi(A4, b4, x0=[0, 0, 0])

print("\nGauss-Seidel method (3 iterations):")
gauss_seidel(A4, b4, x0=[0, 0, 0])

# Test 5: Relaxation method
print("\n" + "=" * 100)
print("TEST 5: Relaxation Method")

A5 = [[3, 1, -1],
      [1, 4, 1],
      [-1, 1, 5]]
b5 = [3, 6, 7]

print("Relaxation method (ω=1.2, 3 iterations):")
relaxation_method(A5, b5, x0=[0, 0, 0], omega=1.2)

# Test 6: Verification with numpy
print("\n" + "=" * 60)
print("TEST 6: Verification with numpy.linalg.solve")

systems = [
    ("System 1", A1, b1),
    ("System 2", A2, b2),
    ("System 3", A3, b3),
    ("System 4", A4, b4),
    ("System 5", A5, b5)
]


# Test of the Gauss system
for name, A, b in systems:
    try:
        np_solution = np.linalg.solve(A, b)
        gauss_solution = gaussian_elimination(A, b)
        error = np.linalg.norm(gauss_solution - np_solution)
        print(f"{name}: Error = {error:.2e}")
    except Exception as e:
        print(f"{name}: Error - {str(e)}")
