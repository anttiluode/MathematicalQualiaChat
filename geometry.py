"""Numerical geometry only. Row vectors throughout; no model dependency."""
import numpy as np

def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def procrustes(x, y):
    u, s, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    return u @ vt, s

def angles(a):
    eig = np.linalg.eigvals(a)
    return np.sort(np.abs(np.angle(eig)))

def phase_distance(a, b):
    return float(np.mean(np.abs(angles(a) - angles(b))))

def fit_geometry(lenses, train, test, dim, permutations, seed):
    """Independent pairwise fits in a training-only *shared* residual basis."""
    rng = np.random.default_rng(seed)
    v = np.stack([unit(x) for x in lenses])
    _, s, vt = np.linalg.svd(v[:, train].reshape(-1, v.shape[-1]), full_matrices=False)
    if dim > len(train) or s[dim-1] < s[0]*1e-6:
        raise ValueError("Dimension must be supported by training directions")
    basis = vt[:dim].T
    q = unit(v @ basis)
    edges = [(0,1),(1,2),(2,0)]
    def fit(shuffle=False):
        rs, metrics = [], []
        for i,j in edges:
            targets = rng.permutation(train) if shuffle else train
            r, sv = procrustes(q[i,train], q[j,targets])
            rs.append(r)
            metrics.append(dict(train_cos=float(np.mean(np.sum((q[i,train]@r)*q[j,targets],axis=1))),
                                test_cos=float(np.mean(np.sum((q[i,test]@r)*q[j,test],axis=1))),
                                test_identity_cos=float(np.mean(np.sum(q[i,test]*q[j,test],axis=1))),
                                singular_ratio=float(sv[-1]/max(sv[0],1e-12)),det=float(np.linalg.det(r))))
        return rs[0]@rs[1]@rs[2], metrics
    h, metrics = fit()
    shuffled = [fit(True) for _ in range(permutations)]
    null = np.stack([a for a,_ in shuffled])
    # A word's displacement under H, not a spatial vortex center.
    displacement = np.linalg.norm(q[0]@h-q[0],axis=1)
    return basis,h,null,dict(edges=metrics,angles_rad=angles(h).tolist(),
        holonomy_distance=float(np.linalg.norm(h-np.eye(dim))/np.sqrt(dim)),
        null_distances=[float(np.linalg.norm(n-np.eye(dim))/np.sqrt(dim)) for n in null],
        null_test_cosines=[[e["test_cos"] for e in m] for _,m in shuffled],
        projected_energy=np.mean(np.sum((v@basis)**2,axis=-1),axis=1).tolist(),
        word_displacement=displacement.tolist(),basis_singular_values=s[:dim].tolist())

def compare_dynamics(a,h,null):
    """A is a row-map, measured independently of the fitted rotations."""
    eig=np.linalg.eigvals(a)
    polar,_=procrustes(np.eye(a.shape[0]),a)
    phase=phase_distance(a,h)
    errors=np.array([phase_distance(a,n) for n in null])
    d=float(np.linalg.norm(polar-h)/np.sqrt(len(h)))
    ds=np.array([np.linalg.norm(polar-n)/np.sqrt(len(h)) for n in null])
    return dict(eigenvalues=[[float(z.real),float(z.imag)] for z in eig],
        radius=float(max(abs(eig))),angles_rad=angles(a).tolist(),
        complex_count=int(np.sum(abs(eig.imag)>1e-5)),
        phase_error=phase,phase_identity_error=phase_distance(a,np.eye(len(a))),phase_null=errors.tolist(),
        phase_p=float((1+sum(errors<=phase))/(1+len(errors))),
        polar_error=d,polar_identity_error=float(np.linalg.norm(polar-np.eye(len(a)))/np.sqrt(len(a))),polar_null=ds.tolist(),
        polar_p=float((1+sum(ds<=d))/(1+len(ds))))
