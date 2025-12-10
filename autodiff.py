import math

# Global TAPE for Reverse Mode AD
TAPE = []

def reset_tape():
    global TAPE
    TAPE = []

class Var:
    def __init__(self, val, parents=None, grad_fn=None, name=None):
        self.val = val
        self.grad = 0.0
        self.parents = parents if parents is not None else []
        self.grad_fn = grad_fn # Function that updates gradients of parents given self.grad
        self.name = name
        
        # If this is an operation result (has parents), record it on tape
        if parents:
            TAPE.append(self)

    def __repr__(self):
        return f"Var(val={self.val}, name={self.name}, grad={self.grad})"

    def backward(self, grad=1.0):
        self.grad += grad
        # Process global tape in reverse
        for node in reversed(TAPE):
            if node.grad_fn:
                node.grad_fn(node.grad)

    # --- Operators ---
    
    def __add__(self, other):
        other = ensure_var(other)
        def _grad(g):
            other.grad += g
            self.grad += g
        return Var(self.val + other.val, parents=[self, other], grad_fn=_grad)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        other = ensure_var(other)
        def _grad(g):
             self.grad += g
             other.grad -= g
        return Var(self.val - other.val, parents=[self, other], grad_fn=_grad)

    def __rsub__(self, other):
        other = ensure_var(other)
        def _grad(g):
            other.grad += g
            self.grad -= g
        return Var(other.val - self.val, parents=[self, other], grad_fn=_grad)

    def __mul__(self, other):
        other = ensure_var(other)
        def _grad(g):
            self.grad += g * other.val
            other.grad += g * self.val
        return Var(self.val * other.val, parents=[self, other], grad_fn=_grad)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = ensure_var(other)
        def _grad(g):
            self.grad += g / other.val
            other.grad += -g * self.val / (other.val ** 2)
        return Var(self.val / other.val, parents=[self, other], grad_fn=_grad)

    def __rtruediv__(self, other):
        other = ensure_var(other)
        def _grad(g):
            other.grad += g / self.val
            self.grad += -g * other.val / (self.val ** 2)
        return Var(other.val / self.val, parents=[self, other], grad_fn=_grad)

    def __neg__(self):
        def _grad(g):
            self.grad -= g
        return Var(-self.val, parents=[self], grad_fn=_grad)

    def __pow__(self, other):
        if isinstance(other, Var):
            # u^v
            val = self.val ** other.val
            def _grad(g):
                if self.val > 0:
                     self.grad += other.val * (self.val ** (other.val - 1)) * g
                     other.grad += val * math.log(self.val) * g
            return Var(val, parents=[self, other], grad_fn=_grad)
        else:
            # u^c
            val = self.val ** other
            def _grad(g):
                self.grad += other * (self.val ** (other - 1)) * g
            return Var(val, parents=[self], grad_fn=_grad)

    # Comparisons (return bool, no grad)
    def __lt__(self, other): return self.val < (other.val if isinstance(other, Var) else other)
    def __gt__(self, other): return self.val > (other.val if isinstance(other, Var) else other)
    def __le__(self, other): return self.val <= (other.val if isinstance(other, Var) else other)
    def __ge__(self, other): return self.val >= (other.val if isinstance(other, Var) else other)


def ensure_var(x):
    if isinstance(x, Var):
        return x
    return Var(x)

# --- Math Functions ---

def sqrt(x):
    x = ensure_var(x)
    val = math.sqrt(x.val)
    def _grad(g):
        x.grad += g / (2 * val)
    return Var(val, parents=[x], grad_fn=_grad)

def exp(x):
    x = ensure_var(x)
    val = math.exp(x.val)
    def _grad(g):
        x.grad += g * val
    return Var(val, parents=[x], grad_fn=_grad)

def log(x):
    x = ensure_var(x)
    val = math.log(x.val)
    def _grad(g):
        x.grad += g / x.val
    return Var(val, parents=[x], grad_fn=_grad)
