def linear_kernel(x, train, query):
    return x[query] @ x[train].T
