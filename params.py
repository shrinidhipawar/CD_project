import math
import autodiff

class ParamStore:
    _params = {} # name -> {'val': float, 'constraint': str}
    
    @classmethod
    def clear(cls):
        cls._params = {}
        
    @classmethod
    def register(cls, name, init_val, constraint='real'):
        if name not in cls._params:
            cls._params[name] = {'val': init_val, 'constraint': constraint}
            
    @classmethod
    def get_var(cls, name):
        """Returns the parameter as a Var, transforming if necessary."""
        if name not in cls._params:
            raise ValueError(f"Param {name} not registered")
        
        p = cls._params[name]
        raw_val = p['val']
        constraint = p['constraint']
        
        # Create a leaf node (no parents) for the raw parameter
        # We name it so we can find it later if needed, but mainly we just hold the object
        raw_var = autodiff.Var(raw_val, name=name)
        
        if constraint == 'positive':
            # Bijector: softplus
            # val = log(1 + exp(raw))
            # We assume the raw value is in real space
            return autodiff.softplus(raw_var)
        else:
            return raw_var

    @classmethod
    def update_params(cls, lr):
        """Standard SGD update on raw parameters using accumulated gradients in TAPE/Leafs."""
        # This is tricky because Var objects are recreated every forward pass.
        # We need to capture the gradients from the specific Var instances used in the LAST forward pass.
        # Wait, the Var instances in TAPE are new every time.
        # But 'raw_var' created in get_var is the leaf.
        # We need to find those leaves.
        # 
        # Strategy: 
        # 1. We keep track of the 'active' leaf Vars created during get_var in the current pass?
        # 2. Or we iterate the global TAPE? No, leaves (no parents) aren't in TAPE usually.
        # 
        # FIX: Let's register leaves in a `active_params` list during usage?
        pass

# We need a way to link the transient Var objects of the computation graph back to the persistent store.
# Revised ParamStore:

class Parameter:
    def __init__(self, value, name, constraint='real'):
        self.value = value
        self.name = name
        self.constraint = constraint
        self.grad_acc = 0.0 # Accumulate grad here across batches/steps if needed
        
    def get_differentiable(self):
        """Creates a Var that links back to this Parameter."""
        v = autodiff.Var(self.value, name=self.name)
        # We attach a hook or simply manually copy grad back?
        # The simplest way: The Var v will receive .grad during backward().
        # We need to extract it. 
        # Let's attach the Parameter object to the Var so we can find it.
        v.param_ref = self 
        
        if self.constraint == 'positive':
            return autodiff.softplus(v)
        return v

class GlobalStore:
    params = {}
    
    @classmethod
    def clear(cls):
        cls.params = {}
    
    @classmethod
    def get_param(cls, name, init_val=0.0, constraint='real'):
        if name not in cls.params:
            cls.params[name] = Parameter(init_val, name, constraint)
        return cls.params[name]
    
    @classmethod
    def active_vars(cls):
        """Return list of Vars corresponding to parameters for the current graph."""
        # Actually, the user calls get_param().get_differentiable()
        # We should probably return the list of Parameter objects 
        # but we need the specific Var instances that have the grads!
        return [] 

# Let's simplify:
# get_param returns a Var. We add that Var to a list 'active_leaves'.
# When updating, we iterate 'active_leaves', read .grad, apply to GlobalStore.

class ActiveSession:
    leaves = []
    
    @classmethod
    def reset(cls):
        cls.leaves = []
        
    @classmethod
    def track(cls, var):
        cls.leaves.append(var)

def get_param_var(name, init_val=0.0, constraint='real'):
    p = GlobalStore.get_param(name, init_val, constraint)
    v = p.get_differentiable()
    
    # If constraint applied, v is the result of softplus (parent is raw).
    # We need the RAW variable (the leaf) to update.
    # softplus(v) -> parent is v.
    
    leaf = v
    if constraint == 'positive':
        # v is softplus node. v.parents[0] is the raw var.
        leaf = v.parents[0]
        
    ActiveSession.track(leaf)
    return v

def optimizer_step(lr):
    for leaf in ActiveSession.leaves:
        if hasattr(leaf, 'param_ref'):
            # GD update
            # Gradient Ascent on ELBO -> w = w + lr * grad
             leaf.param_ref.value += lr * leaf.grad
             
             # Reset grad for next pass
             leaf.grad = 0.0
