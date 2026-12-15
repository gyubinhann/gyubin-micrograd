import math

class Value:
    """ stores a single scalar value and its gradient """

    def __init__(self, data, _children=()):
        self.data = data
        self.grad = 0
        self._backward = lambda: None # not 100% sure about the syntax
        self._prev = set(_children)

    def __add__(self, other):
        # make sure other is a Value object
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        # addition propagates gradients
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        # make sure other is a Value object
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        # multiplication is other's data (not gradient) * out's data
        def _backward():
            self.grad += out.grad * other.data
            other.grad += out.grad * self.data
        out._backward = _backward

        return out

    def __pow__(self, other):
        # make sure other is an int/float
        assert isinstance(other, (int, float))
        out = Value(self.data ** other, (self,))

        # use normal derivative power rule here
        def _backward():
            self.grad += out.grad * (other * self.data ** (other - 1))
        out._backward = _backward

        return out


    def relu(self):
        # condition is self.data ≥ 0
        out = Value((0 if self.data < 0 else self.data), (self,))

        def _backward():
            # by convention, gradient is 0 for relu at 0
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
        out = Value(t, (self,))

        def _backward():
            self.grad += (1-t**2) * out.grad
        out._backward = _backward

        return out


    def exp(self):
        x = self.data
        out = Value(math.exp(x), (self,))

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        
        return out


    def backward(self):
        # run Tarjan's algorithm to toposort
        topo = []
        visited = set()

        def dfs(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    dfs(child)
                topo.append(v)
        dfs(self)

        # crucially, set self's gradient to 1
        self.grad = 1
        for elem in reversed(topo):
            elem._backward()


    def __neg__(self): # -self
        return self * -1

    def __radd__(self, other): # other + self
        return self + other

    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return other + (-self)

    def __rmul__(self, other): # other * self
        return self * other

    def __truediv__(self, other): # self / other
        return self * other ** -1

    def __rtruediv__(self, other): # other / self
        return other * self ** -1

    def __repr__(self):
        return f"Value(Data={self.data}, Grad={self.grad})"
