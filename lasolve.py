# %%
# %%
import numpy as np
from numba import njit  # type: ignore

# %%
## Custom type-hints
type Matrix = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type Vector = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


# %%


@njit
def forward_subs(
    L_in: Matrix,
    b_in: Vector | Matrix,
) -> Vector:
    # fmt: off
    n: int = b_in[:, 0].size  # Find the dymension of the result vector (Vektorized version)
    # fmt: on

    L: Matrix = L_in.astype(np.float64)
    b: Vector | Matrix = b_in.astype(np.float64)
    x: Vector | Matrix = np.zeros_like(b_in)  # Initializing result vector

    for i in range(n):
        x[i] = 1 / L[i, i] * (b[i] - L[i, :i] @ x[:i])
    return x


@njit
def backward_subs(
    U_in: Matrix,
    b_in: Vector,
) -> Vector:
    # fmt: off
    n: int = b_in[:, 0].size  # Find the dymension of the result vector (Vektorized version)
    # fmt:on
    U: Matrix = U_in.astype(np.float64)
    b: Vector = b_in.astype(np.float64)
    x: Vector = np.zeros_like(b_in)  # Intializing result vector

    for i in range(n - 1, -1, -1):
        x[i] = 1 / U[i, i] * (b[i] - U[i, i + 1 :] @ x[i + 1 :])
    return x


@njit
def gauss_elimination(
    A_in: Matrix,
    b_in: Vector,
) -> tuple[Matrix, Vector]:
    """
    Performs Gaussian elimination to transform a linear system into upper triangular form.

    Parameters
    ----------
    A_in : numpy.ndarray
        Input coefficient matrix of shape (n, n)
    b_in : numpy.ndarray
        Input right-hand side vector of shape (n,)

    Returns
    -------
    U : numpy.ndarray
        Upper triangular matrix resulting from elimination
    b : numpy.ndarray
        Transformed right-hand side vector

    Notes
    -----
    This implementation assumes that no zeros appear on the diagonal during
    elimination. For a more robust implementation, pivoting should be added.
    """
    n: int = b_in.shape[0]
    A: Matrix = A_in.astype(np.float64)
    b: Vector = b_in.astype(np.float64)
    # Ab = np.column_stack([A,b]).reshape(n,n+1)  # Augmented matrix

    for j in range(n - 1):
        for i in range(j + 1, n):
            α = A[i, j] / A[j, j]  # Coefficient for multiplication
            A[i, j:] -= α * A[j, j:]  # This eliminates Ab[i,j]
            b[i] -= α * b[j]

    return A, b  # Ab[:,:-1], Ab[:,-1:]              # Return modified A and b


@njit
def lu_factor(A: Matrix) -> tuple[Matrix, Matrix]:
    """
    Compute the LU factorization of a matrix.

    Performs LU decomposition without pivoting, decomposing matrix A into
    a lower triangular matrix L and an upper triangular matrix U such that
    A = LU.

    Parameters
    ----------
    A : Matrix
        Input square matrix to be factorized. Must be non-singular and not
        require pivoting.

    Returns
    -------
    L : Matrix
        Lower triangular matrix with ones on the diagonal.
    U : Matrix
        Upper triangular matrix.

    Notes
    -----
    This implementation uses Gaussian elimination without partial pivoting.
    It will fail if a zero pivot is encountered. For general matrices,
    consider using LU factorization with pivoting.

    The algorithm performs the factorization in-place on a copy of the input
    matrix, with time complexity O(n³).

    Examples
    --------
    >>> A = np.array([[2, 1, 1], [1, 1, -2], [1, 2, 1]], dtype=np.float64)
    >>> L, U = lu_factor(A)
    >>> np.allclose(L @ U, A)
    True
    """

    U: Matrix = A.astype(np.float64)
    n: int = U[0, :].size
    L: Matrix = np.eye(n)  # type: ignore

    for j in range(n - 1):
        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]  # set coefficient
            U[i, j:] -= L[i, j] * U[j, j:]  # apply gaussian elimination

    return L, U


@njit
def inversion(A_in: Matrix) -> Matrix:
    """
    Compute the inverse of a square matrix using LU factorization.

    This function calculates the matrix inverse by solving the system AX = I,
    where I is the identity matrix, using LU decomposition followed by forward
    and backward substitution for each column of the identity matrix.

    Parameters
    ----------
    A_in : Matrix
        Input square matrix to be inverted. Must be non-singular.

    Returns
    -------
    Matrix
        The inverse of the input matrix A, such that A @ A_inv = I.

    Notes
    -----
    The algorithm proceeds in three steps:
    1. LU factorization: A = LU
    2. Forward substitution: solve LY = I for Y
    3. Backward substitution: solve UX = Y for X

    This implementation does not use pivoting, so it will fail for matrices
    that require row exchanges during factorization.

    Time complexity: O(n³)

    Warnings
    --------
    This function will fail if the matrix is singular or requires pivoting
    during LU factorization.

    Examples
    --------
    >>> A = np.array([[4, 3], [3, 2]], dtype=np.float64)
    >>> A_inv = inversion(A)
    >>> np.allclose(A @ A_inv, np.eye(2))
    True
    """

    A: Matrix = A_in.astype(np.float64)
    I: Matrix = np.eye(*A.shape)  # type: ignore

    L, U = lu_factor(A)

    Ys: Matrix = forward_subs(L, I)
    Xs: Matrix = backward_subs(U, Ys)
    return Xs


@njit
def ldu_factor(A: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """
    Compute the LDU factorization of a matrix.

    Performs LDU decomposition, decomposing matrix A into a lower triangular
    matrix L with ones on the diagonal, a diagonal matrix D, and an upper
    triangular matrix U with ones on the diagonal, such that A = LDU.

    Parameters
    ----------
    A : Matrix
        Input square matrix to be factorized. Must be non-singular and not
        require pivoting.

    Returns
    -------
    L : Matrix
        Lower triangular matrix with ones on the diagonal.
    D : Matrix
        Diagonal matrix containing the pivot elements.
    U : Matrix
        Upper triangular matrix with ones on the diagonal.

    Notes
    -----
    This function builds on the LU factorization by extracting the diagonal
    elements from U into a separate diagonal matrix D, then normalizing U
    to have ones on its diagonal.

    The decomposition satisfies: A = L @ D @ U

    This implementation does not use pivoting and will fail if a zero pivot
    is encountered during the LU factorization step.

    Time complexity: O(n³) (dominated by the LU factorization)

    Examples
    --------
    >>> A = np.array([[2, 1, 1], [1, 1, -2], [1, 2, 1]], dtype=np.float64)
    >>> L, D, U = ldu_factor(A)
    >>> np.allclose(L @ D @ U, A)
    True
    """
    L, U = lu_factor(A)
    D: Matrix = np.zeros_like(U)
    np.fill_diagonal(D, np.diag(U))
    U: Matrix = U / np.diag(D)[:, None]
    return L, D, U


@njit
def cholesky(A_in: Matrix) -> Matrix:
    """
    Compute the Cholesky factorization of a positive definite matrix.

    Decomposes a positive definite matrix A into the product of a lower
    triangular matrix L and its transpose, such that A = L @ L.T.

    Parameters
    ----------
    A_in : Matrix
        Input square matrix to be factorized. Must be positive definite
        (which implies it is symmetric).

    Returns
    -------
    L : Matrix
        Lower triangular Cholesky factor such that A = L @ L.T.

    Notes
    -----
    The Cholesky decomposition is approximately twice as efficient as LU
    decomposition for positive definite matrices, requiring only O(n³/3)
    operations compared to O(2n³/3) for LU.

    This algorithm computes elements of L row by row using the recurrence:
    - Diagonal elements: L[i,i] = sqrt(A[i,i] - sum(L[i,k]² for k < i))
    - Off-diagonal elements: L[j,i] = (A[j,i] - sum(L[i,k]*L[j,k] for k < i)) / L[i,i]

    The factorization will fail (produce NaN or raise an error) if the
    matrix is not positive definite.

    Time complexity: O(n³/3)

    Examples
    --------
    >>> A = np.array([[4, 2, 1], [2, 5, 3], [1, 3, 6]], dtype=np.float64)
    >>> L = cholesky(A)
    >>> np.allclose(L @ L.T, A)
    True

    See Also
    --------
    lu_factor : General LU factorization for any non-singular matrix
    """

    A: Matrix = A_in.astype(float)
    L: Matrix = np.zeros_like(A)
    n: int = A.shape[0]

    for i in range(n):
        L[i, i] = np.sqrt(A[i, i] - L[i, :i] @ L[i, :i])

        for j in range(i + 1, n):
            L[j, i] = (A[j, i] - L[i, :i] @ L[j, :i]) / L[i, i]
    return L


@njit
def lu_pivot(A: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """
    Compute the LU factorization with partial pivoting.

    Decomposes matrix A with row permutations into lower triangular matrix L,
    upper triangular matrix U, and permutation matrix P, such that PA = LU.

    Parameters
    ----------
    A : Matrix
        Input square matrix to be factorized.

    Returns
    -------
    L : Matrix
        Lower triangular matrix with ones on the diagonal.
    U : Matrix
        Upper triangular matrix.
    P : Matrix
        Permutation matrix representing the row exchanges performed during
        factorization.

    Notes
    -----
    This implementation uses partial pivoting to ensure numerical stability
    and avoid division by zero. At each step j, the algorithm:
    1. Finds the row with the largest absolute value in column j (from row j
       onwards)
    2. Swaps rows if the pivot element is smaller than 1e-15 in absolute value
    3. Performs Gaussian elimination on the remaining rows

    The permutation matrix P satisfies: PA = LU, or equivalently: A = P.T @ L @ U

    Partial pivoting significantly improves numerical stability compared to
    LU factorization without pivoting, especially for matrices with small or
    zero diagonal elements.

    Time complexity: O(n³)

    Examples
    --------
    >>> A = np.array([[0, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64)
    >>> L, U, P = lu_pivot(A)
    >>> np.allclose(P @ A, L @ U)
    True
    >>> np.allclose(A, P.T @ L @ U)
    True

    See Also
    --------
    lu_factor : LU factorization without pivoting
    """
    U: Matrix = np.copy(A)
    n: int = U[0, :].size
    L: Matrix = np.identity(n)
    P: Matrix = np.identity(n)
    p = np.arange(n)

    for j in range(n - 1):
        if np.abs(U[j, j]) < 1e-15:
            k = np.argmax(np.absolute(U[j:, j])) + j
            p[np.array([k, j])] = p[np.array([j, k])]
            U[np.array([k, j])] = U[np.array([j, k])]
            L[j:, :j][np.array([k - j, 0])] = L[j:, :j][np.array([0, k - j])]

        for i in range(j + 1, n):
            L[i, j] = U[i, j] / U[j, j]
            U[i, j:] -= L[i, j] * U[j, j:]
    P = P[p]
    return L, U, P
