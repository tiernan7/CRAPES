"""Gaussian observation geometry for deterministic reaction networks."""
import argparse
import json
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import null_space


class Network:
    def __init__(self, spec):
        names = spec["species"]
        rx = spec["reactions"]
        self.n, self.m = len(names), len(rx)
        if len(set(names)) != self.n:
            raise ValueError("Species names must be unique")
        def counts(side):
            a = np.zeros((self.n, self.m), dtype=int)
            for j, reaction in enumerate(rx):
                for name, count in reaction[side].items():
                    if not isinstance(count, int) or count < 0:
                        raise ValueError("Stoichiometric counts must be nonnegative integers")
                    a[names.index(name), j] = count
            return a
        self.orders = counts("reactants")
        self.net = counts("products") - self.orders
        rates = np.array([r["k"] for r in rx])
        if np.any(rates <= 0):
            raise ValueError("Positive rates required")
        self.theta = np.log(rates)
        self.basis = None
        if spec.get("learn_structure", False):
            gamma = np.array(spec["composition"])
            if not np.allclose(gamma @ self.net, 0):
                raise ValueError("Reactions violate composition constraints")
            if not np.array_equal(self.orders, np.maximum(-self.net, 0)):
                raise ValueError("Signed structure mode cannot encode shared reactant/product species")
            self.basis = null_space(gamma)
            weights = self.basis.T @ (-self.net)
            self.theta = np.r_[self.theta, weights.ravel()]
        self.x0 = np.array(spec["initial"], dtype=float)
        self.t = np.array(spec["times"], dtype=float)
        self.obs = [names.index(s) for s in spec["observe"]]
        self.sigma = np.broadcast_to(spec["sigma"], (len(self.obs),))
        if (self.x0.shape != (self.n,) or np.any(self.x0 < 0) or
            len(self.t) == 0 or self.t[0] < 0 or self.t[-1] <= 0 or
            np.any(np.diff(self.t) <= 0) or np.any(self.sigma <= 0)):
            raise ValueError("Invalid concentrations, sampling times, or noise scales")
        if self.basis is not None and np.any(self.x0 <= 0):
            raise ValueError("Structure derivatives require strictly positive concentrations")

    def rhs(self, x, p, xp):
        # xp is a NumPy-compatible module. Multiplication handles x=0 for integer orders.
        if self.basis is None:
            rates = xp.exp(p)
            for i,j in zip(*np.nonzero(self.orders)):
                factor = x[i] if self.orders[i,j] == 1 else x[i] ** int(self.orders[i,j])
                rates = rates * xp.where(np.arange(self.m) == j, factor, 1.)
            return xp.dot(self.net, rates)
        nu = xp.dot(self.basis, xp.reshape(p[self.m:], (-1,self.m)))
        alpha = nu * (self.orders > 0)
        return -xp.dot(nu, xp.exp(p[:self.m] + xp.dot(xp.log(x), alpha)))

    def response(self, p, xp, steps):
        x = self.x0
        out = []
        previous = 0.
        for t in self.t:
            h = (t - previous) / steps
            if h:
                for _ in range(steps):
                    a = self.rhs(x,p,xp)
                    b = self.rhs(x+h*a/2,p,xp)
                    c = self.rhs(x+h*b/2,p,xp)
                    d = self.rhs(x+h*c,p,xp)
                    x = x+h*(a+2*b+2*c+d)/6
            out.append(x[self.obs] / self.sigma)
            previous = t
        return xp.concatenate(out)

    def analytic(self,p,v):
        # Differentiate the continuous vector field, then integrate J and q.
        x = sp.Matrix(sp.symbols(f'x:{self.n}'))
        pars = sp.Matrix(sp.symbols(f'p:{len(p)}'))
        net, orders = sp.Matrix(self.net), sp.Matrix(self.orders)
        if self.basis is not None:
            nu = sp.Matrix(self.basis)*sp.Matrix(len(p)//self.m-1,self.m,list(pars)[self.m:])
            net = -nu
            orders = nu.multiply_elementwise(sp.Matrix((self.orders>0).astype(int)))
        rates = sp.Matrix([sp.exp(pars[j])*sp.prod(x[i]**orders[i,j] for i in range(self.n))
                           for j in range(self.m)])
        f = net*rates
        z = x.col_join(pars)
        tangent = sp.Matrix(sp.symbols(f'd:{len(z)}'))
        jac = f.jacobian(z)
        curv = (jac*tangent).jacobian(z)*tangent
        evaluate = sp.lambdify([x,pars,tangent], [f,jac,curv], 'numpy', cse=True)
        def augmented(t,state):
            s = state[self.n:-self.n].reshape(self.n,-1)
            f,j,b = evaluate(state[:self.n],p,np.r_[s@v,v])
            a = j[:,:self.n]
            return np.r_[f.ravel(),(a@s+j[:,self.n:]).ravel(),a@state[-self.n:]+b.ravel()]
        sol = solve_ivp(augmented,(0,self.t[-1]),np.r_[self.x0,np.zeros(self.n*(len(p)+1))],
                        t_eval=self.t,rtol=1e-10,atol=1e-12,method='DOP853')
        if not sol.success:
            raise RuntimeError(sol.message)
        states = sol.y.T
        s = states[:,self.n:-self.n].reshape(-1,self.n,len(p))[:,self.obs,:]
        q = states[:,-self.n:][:,self.obs]
        return (s/self.sigma[None,:,None]).reshape(-1,len(p)), (q/self.sigma).ravel()

    def derivatives(self,method,p,v,steps=12,h=1e-3):
        if method == 'analytic':
            return self.analytic(p,v)
        if method == 'ad':
            import torch
            tensor = lambda x: torch.as_tensor(x,dtype=torch.float64)
            net, order = tensor(self.net), tensor(self.orders)
            basis = tensor(self.basis) if self.basis is not None else None
            def response(u):
                if basis is None:
                    def rhs(x):
                        rates = torch.exp(u)
                        for i,j in zip(*np.nonzero(self.orders)):
                            rates = rates * torch.where(torch.arange(self.m)==j,
                                x[i]**int(self.orders[i,j]),1.)
                        return net @ rates
                else:
                    nu = basis @ u[self.m:].reshape(-1,self.m)
                    alpha = nu * (order>0)
                    def rhs(x):
                        return -nu @ torch.exp(u[:self.m] + torch.log(x) @ alpha)
                x = tensor(self.x0)
                out = []
                previous = 0.
                for t in self.t:
                    hdt = (t-previous)/steps
                    if hdt:
                        for _ in range(steps):
                            a = rhs(x)
                            b = rhs(x+hdt*a/2)
                            c = rhs(x+hdt*b/2)
                            d = rhs(x+hdt*c)
                            x = x+hdt*(a+2*b+2*c+d)/6
                    out.append(x[self.obs]/tensor(self.sigma.copy()))
                    previous=t
                return torch.cat(out)
            point, velocity = tensor(p), tensor(v)
            def first(u):
                return torch.func.jvp(response,(u,),(velocity,))[1]
            j = torch.func.jacfwd(response)(point)
            q = torch.func.jvp(first,(point,),(velocity,))[1]
            return j.detach().numpy(),q.detach().numpy()
        if method != 'fd':
            raise ValueError(method)
        r = lambda u: self.response(u,np,steps)
        j = np.column_stack([(r(p+h*d)-r(p-h*d))/(2*h) for d in np.eye(len(p))])
        return j,(r(p+h*v)-2*r(p)+r(p-h*v))/h**2


def geometry(j,q):
    # SVD solve avoids squaring the condition number in the acceleration solve.
    a,_,rank,_ = np.linalg.lstsq(j,-q,rcond=None)
    return j.T@j, a if rank == j.shape[1] else None


def geodesic(model, method, p, v, duration, steps=12, h=1e-3, events=None):
    """Integrate the affine geodesic until duration (full-rank smooth chart only)."""
    def rhs(t,state):
        point, velocity = np.split(state,2)
        j,q = model.derivatives(method,point,velocity,steps,h)
        _,a = geometry(j,q)
        if a is None:
            raise ValueError("Singular observation metric along geodesic")
        return np.r_[velocity,a]
    solution = solve_ivp(rhs,(0,duration),np.r_[p,v],rtol=1e-6,atol=1e-8,events=events)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('--steps',type=int,default=12)
    parser.add_argument('--h',type=float,default=1e-3)
    parser.add_argument('--trace', type=float, default=0., help='Optional affine geodesic duration')
    args = parser.parse_args()
    if args.steps < 1 or args.h <= 0:
        parser.error("steps and h must be positive")
    spec = json.loads(args.model.read_text())
    model = Network(spec)
    p = model.theta
    v = np.array(spec.get('direction',np.ones(len(p))),dtype=float)
    if v.shape != p.shape or np.linalg.norm(v)==0:
        raise ValueError("direction must be a nonzero vector in parameter coordinates")
    v /= np.linalg.norm(v)
    result = {}
    for method in ('analytic','ad','fd'):
        j,q = model.derivatives(method,p,v,args.steps,args.h)
        f,a = geometry(j,q)
        arrays = dict(J=j,Avv=q,FIM=f)
        if a is not None:
            arrays['acceleration'] = a
        if method=='analytic':
            reference=arrays
        result[method] = {k: val.tolist() for k,val in arrays.items()}
        result[method]['absolute_errors_vs_analytic'] = {
            k:float(np.linalg.norm(val-reference[k])) for k,val in arrays.items() if k in reference}
        if args.trace:
            path = geodesic(model,method,p,v,args.trace,args.steps,args.h)
            result[method]['path'] = dict(t=path.t.tolist(),theta=path.y[:len(p)].T.tolist())
    print(json.dumps(dict(theta=p.tolist(),direction=v.tolist(),methods=result),allow_nan=False))

if __name__ == '__main__':
    main()
