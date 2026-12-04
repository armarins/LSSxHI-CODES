import time, os
import numpy as np
from copy import deepcopy as dcopy

c_light = 299792458/1e3 #km/s
nu_HI   = 1420.405751768 #MHz
STERADIAN = np.radians(1/60)**2 #arcmin to steradian
####################################
def find_active_z_support(W_func, z_min, z_max, n_scan=5000, rtol=1e-5):
    '''
    Find the subinterval [z_active_min, z_active_max] within [z_min, z_max]
    where |W_func(z)|>rtol*max(|W_func|)
    '''
    zscan = np.linspace(z_min, z_max, n_scan)
    Wvals = np.abs(np.nan_to_num(W_func(zscan), nan=0.0))
    Wmax = np.max(Wvals)
    if Wmax==0.0: return z_min,z_max
        
    idx = np.where(Wvals>rtol*Wmax)[0]
    if idx.size==0: return z_min,z_max

    dz = zscan[1]-zscan[0]
    za = max( z_min, zscan[idx[ 0]]-dz )
    zb = min( z_max, zscan[idx[-1]]+dz )    
    return float(za), float(zb)

def kernel_galaxy_nodes(z_nodes, W_overd_func, config_dict, camb_params=None, camb_results=None, include_rsd=False, f_interp=None):
    """
    Evaluate galaxy clustering kernels on quadrature nodes z_nodes:
        overdensity: W_g^(overd)(z) = b_g(z)*n_i(z)
        rsd:         W_g^(rsd)(z)   = f(z)*n_i(z)  
    """
    z_nodes = np.asarray(z_nodes, dtype=float)
    W_overd = np.nan_to_num(W_overd_func(z_nodes), nan=0.0)
    W_rsd   = None

    if include_rsd:
        import cross_functions_theory as cxft
        if f_interp is None:
            f_interp = cxft.get_growth_rate_interp(camb_params, camb_results)
        bg = cxft.get_bias_model(bias_model=config_dict['bias_model'],bias_value=config_dict['bias_value'],
                                 pars=config_dict,
                                 path_to_file=config_dict['path_to_bias_file'],
                                 z_range=z_nodes)
        ni   = np.where(bg!=0.0, W_overd/bg, 0.0)
        W_rsd = f_interp(z_nodes)*ni

    return W_overd, W_rsd
    
def kernel_hi_nodes(z_nodes, z_min, z_max, camb_params, camb_results, config_dict, include_rsd_HI=False, f_interp=None):
    import cross_functions_theory_4forecast as c4ft
    '''
    Evaluate (ith)kernel at z:  
        overdensity: WHI^(overd)(z) = bHI(z)*THI(z)/(zmax-zmin)
        rsd:         WHI^(rsd)(z)   =   f(z)*THI(z)/(zmax-zmin)        
    directly on quadrature nodes znodes inside [zmin,zmax]
    '''
    W_overd,W_rsd = None,None
    z_nodes  = np.asarray(z_nodes, dtype=float)
    w_tophat = 1/(z_max-z_min)  # (normalized) tophat windoe for i-th channel
    THI = c4ft.hi_brightness_temperature(camb_params=camb_params, camb_results=camb_results,
                                         z=z_nodes, 
                                         model=config_dict['omegaHI_model'], fit_OHI=config_dict['fit_omegaHI'],
                                         OHI=config_dict['omegaHI'], use_input=False)
    THI = np.asarray(THI, dtype=float).ravel() #flattens, make the array into a 1Darray. faster and cheaper than flatten

    if (not config_dict['fit_biasHI']) or (config_dict['biasHI'] is None):
        bHI = c4ft.omegaHI_biasHI(model=config_dict['biasHI_model'], z=z_nodes)['biasHI']
        bHI = np.asarray(bHI, dtype=float).ravel()
    else:
        bHI = float(config_dict['biasHI'])*np.ones_like(z_nodes)
    W_overd=bHI*THI*w_tophat
    if include_rsd_HI:
        if f_interp is None:
            import cross_functions_theory as cxft
            f_interp = cxft.get_growth_rate_interp(camb_params, camb_results)        
        W_rsd    = f_interp(z_nodes)*THI*w_tophat
    return W_overd,W_rsd

    
    
def gauss_legendre_z_grid(za,zb,nz):
    '''
    Return sorted nodes z_nodes and weights w(z) for integral over [za,zb]

    idea: int_za^zb dz f(z) ~ 0.5(zb-za) sum w(x)f(x)
    x  = points for Gauss-Legendre quadrature approximation
    nz = provides the degree, that is used to fix the number of sample points and weights

    tip: for delta chi ~35-45 Mpc and k<1/Mpc, as the ones for LOWZ-HI, 
    nz within [150,250] is more than enough to high precision
    For CMBlensing or Galaxy bins ng=10, nz within [400,800] instead.
    '''
    x,w = np.polynomial.legendre.leggauss(nz) #on [-1,1] already ascending
    znodes = 0.5*(zb-za)*x + 0.5*(za+zb)
    wz = 0.5*(zb-za)*w
    return znodes, wz

def build_hybrid_k_grid(chi_max, k_min=1e-5,k_split=1e-2,k_max=0.6,nklog =150,npp=10):
    '''
    it is better to use a linear spacing where there is oscillatory Bessel regime (k>1e-2/Mpc)
    for the other parts, tipically within k in [1e-5,1e-2]/Mpc, the logspacing is more than enough
    k_plit: define the regime where we split from log to linear regime.
    [kmin , kplit]: log regime
    [kplit,  kmax]: linear regime    

    spacing in linear one can be generate use a k-step of delta_k = pi/npp/chi_max; where npp is the number of point per half-period (osc)
    '''
    klog = np.geomspace(k_min,k_split,nklog,endpoint=False)
    dk   = np.pi/(npp*chi_max)
    nlin = int(np.ceil( (k_max-k_split)/dk ))+1
    klin = np.linspace(k_split,k_max,nlin)
    return np.concatenate([klog,klin])

def build_jl_table(ell, x_max, dx=0.02, include_rsd=False):
    """
    Evaluate jl(x) once on a fine 1D x-grid for all tracers at this ell
    """
    from scipy.special import spherical_jn
    ell    = int(ell)
    x_tab  = np.arange(0.0, x_max+2*dx, dx)
    jl_tab = spherical_jn(int(ell), x_tab)
    if not include_rsd:
        return x_tab, jl_tab, None
    #sphBESSEL for recursive relation
    c0 = (2*ell**2+2*ell-1)/((2*ell-1)*(2*ell+3))         #c_(l,0) = (2l^2+2l-1)/((2l-1)*(2l+3))
    cp = -((ell+1)*(ell+2)) / ((2*ell + 1) * (2*ell + 3)) #c_(l,2) = - ((l+1)(l+2))/((2l+1)*(2l+3))
    neg_jldd_tab = c0 * jl_tab + cp * spherical_jn(ell + 2, x_tab)
    if ell >= 2:
        cm = -(ell*(ell-1))/((2*ell-1)*(2*ell+1))  #c_(l,-2) = - (l(l-1))/((2l-1)*(2l+1))
        neg_jldd_tab += cm * spherical_jn(ell - 2, x_tab)
    return x_tab, jl_tab, neg_jldd_tab

    
def compute_delta_ell(ell, k_grid, chi_nodes, weighted_overd, weighted_rsd=None, jl_table=None):
    """
    Compute the non-Limber radial transfer function Delta_ell(k).
    
    Sum the weighted overdensity kernel against j_ell(k*chi), optionally
    adding the weighted redshift-space distortion (RSD) contribution
    against -j_ell''(k*chi).
    
    Parameters
    ----------
    ell       : int
        Angular multipole.
    k_grid    : numpy.ndarray, shape (nk,)
        Increasing, floating-point wavenumber grid in inverse Mpc.
    chi_nodes : numpy.ndarray, shape (nz,)
        Increasing, positive comoving radial distances in Mpc.
    weighted_overd : numpy.ndarray, shape (nz, nk)
        Overdensity kernel multiplied by redshift quadrature weights
        and sqrt(P(k, z)), as returned by ``make_tracer``.
    weighted_rsd : numpy.ndarray, shape (nz, nk), optional
        RSD kernel with the same quadrature and power-spectrum weighting.
        Included only when ''jl_table'' also supplies -j_ell``.
    jl_table     : tuple of numpy.ndarray, optional
        Tuple ''(x_tab, jl_tab, neg_jldd_tab)'' containing tabulated
        arguments, j_ell(x), and optionally -j_ell''(x). Values are
        linearly interpolated at x = k*chi. If omitted, j_ell is
        evaluated directly and the RSD contribution is skipped.
    
    Returns
    -------
    delta : numpy.ndarray, shape (nk,)
        Transfer function on ``k_grid``. Entries outside the internally
        selected, multipole-dependent k interval are set to zero.
    
    Notes
    -----
    Primes denote derivatives with respect to x = k*chi. Input weights
    must already include all quadrature factors; this function only
    sums over radial nodes.
    """    
    delta   = np.zeros_like(k_grid)
    chi_min = chi_nodes[0]
    chi_max = chi_nodes[-1]
    dchi    = max(chi_max - chi_min, 1.0)
    klow    = max(k_grid[0], (ell-6*(ell**(1./3.))-15.)/chi_max) if ell>20 else k_grid[0]#lower k
    khigh   = (ell+0.5)/chi_min + 20.0*np.pi/ dchi
    mask    = (k_grid>=klow) & (k_grid<=khigh)  
    
    neg_jldd_tab = None #neg_jldd_tab: neg=negative; jldd=d^2/(dxdx)(jl). -jl''
    x  = chi_nodes[:,None]*k_grid[mask][None,:]  #x = k*chi. shape: [nz,nk]
    if jl_table is not None:
        x_tab, jl_tab, neg_jldd_tab = jl_table
        jl = np.interp(x, x_tab, jl_tab)
    else:
        from scipy.special import spherical_jn
        jl = spherical_jn(int(ell), x)

    delta[mask] = np.sum(weighted_overd[:,mask]*jl, axis=0)
    
    if (weighted_rsd is not None) and (neg_jldd_tab is not None):
        neg_jldd = np.interp(x, x_tab, neg_jldd_tab)
        delta[mask] += np.sum(weighted_rsd[:,mask]*neg_jldd, axis=0)    
    return delta


def make_tracer(z_nodes, wz, W_overd, W_rsd, camb_results, pk_interp, k_grid):
    """
    Prepare radial nodes and weighted kernels for a tracer.
    
    Multiply each kernel by its redshift quadrature weight and sqrt(P(k, z))
    for use in ''compute_delta_ell''.
    
    Parameters
    ----------
    z_nodes : numpy.ndarray, shape (nz,)
        Redshift quadrature nodes.
    wz      : numpy.ndarray, shape (nz,)
        Redshift quadrature weights.
    W_overd : numpy.ndarray, shape (nz,)
        Overdensity kernel evaluated at ''z_nodes''.
    W_rsd   : numpy.ndarray, shape (nz,), or None
        Redshift-space distortion kernel evaluated at ''z_nodes''.
        If None, no weighted RSD kernel is computed.
    camb_results : camb.results.CAMBdata
        CAMB results providing comoving radial distances in Mpc.
    pk_interp    : object
        Matter power-spectrum interpolator exposing
        ``P(z_nodes, k_grid, grid=True)``, with wavenumber and power-spectrum
        units consistent with distances in Mpc.
    k_grid  : numpy.ndarray, shape (nk,)
        Wavenumber grid in inverse Mpc.
    
    Returns
    -------
    chi : numpy.ndarray, shape (nz,)
        Comoving radial distances at ''z_nodes'', in Mpc.
    wo : numpy.ndarray, shape (nz, nk)
        Weighted overdensity kernel, ''wz*W_overd*sqrt(P(k, z))''.
    wr : numpy.ndarray, shape (nz, nk), or None
        Weighted RSD kernel, ''wz*W_rsd*sqrt(P(k, z))'', or None
        when ''W_rsd'' is None.
    
    Notes
    -----
    Negative interpolated power-spectrum values are clipped to zero
    before taking the square root.
    """    
    chi    = camb_results.comoving_radial_distance(z_nodes)
    sqrtPk = np.sqrt( np.maximum( pk_interp.P(z_nodes,k_grid,grid=True), 0.0) )
    wo     = (wz*W_overd)[:,None]*sqrtPk
    wr     = (wz*W_rsd  )[:,None]*sqrtPk if W_rsd is not None else None
    return (chi, wo, wr)    


def build_count_bin(ibin, base_params, camb_params, camb_results, f2name,  edges=None):
    '''
    Dictionary that receives the Galaxy Density parameters, generates the Galaxy Density Kernel,
    Identifies the relevant z-region and returns the general info:
    Return:
        ibin: galaxy density bin used to calculate the kernel
        W: galaxy density kernel
        p: dictionary used to generate W. Contains the Galaxy tracer information
        zs: interval with relevant Kernel info
    '''
    import cross_functions_theory_4forecast as c4ft     
    p = dcopy(base_params); p['bin_to_use'] = ibin
    W = c4ft.kernel_galaxy_clustering_i_vec(camb_params         = camb_params, 
                                            camb_results        = camb_results, 
                                            growth_rate_f       = None, 
                                            Np                  = 30000, 
                                            pars                = p,
                                            ibin                = p['bin_to_use'   ],
                                            bias_model          = p['bias_model'   ], 
                                            bias_value          = p['bias_value'   ],
                                            include_rsd         = False, 
                                            path_to_bias_file   = p['path_to_bias_file'],
                                            get_interp_function = 1,
                                            get_dict_format     = False,      
                                            verbose             = False)
    zs = find_active_z_support(W, p['z_min'], p['z_max'])
    if edges is None:
        edges = galaxy_bin_edges(p)    
    header =  "[1] l, [>2] {f1}-{f1} Cl [multipoles, redshift/frequency bin] --survey: {s} | --dataset: {d} | bin: {b}".format(
        f1=f2name,s =p['survey'].upper(), d =p['dataset'].upper(),b =p['bin_to_use']) 
    return {'ibin': ibin, 'W': W, 'params': p, 'z_support': zs,
            'quad_bound'      : edges[ibin:ibin+2], 'quad_limit'      : 5000,
            'quad_bound_cross': edges[ibin:ibin+2], 'quad_limit_cross': 5000,
            'header': header}    

    
def cl_block(k, DA, DB, int_type='s'):
    """
    Compute angular power spectra for all pairs of two tracer sets.
    
    Evaluate Cl[a, b] = (2/pi)*integral dk k**2 DA[a,k]DB[b,k]
    using Simpson's rule along the wavenumber axis.
    
    Parameters
    ----------
    k : numpy.ndarray, shape (nk,)
        Increasing wavenumber grid in inverse Mpc.
    DA : numpy.ndarray, shape (nA, nk)
        Radial transfer functions for the first tracer set at a fixed
        angular multipole.
    DB : numpy.ndarray, shape (nB, nk)
        Radial transfer functions for the second tracer set at the same
        multipole, evaluated on the same wavenumber grid.
    int_type : str, optional
        Currently unused. Integration always uses Simpson's rule.
    
    Returns
    -------
    out : numpy.ndarray, shape (nA, nB)
        Angular power spectra for every pair of tracers, with rows
        corresponding to ``DA`` and columns to ``DB``.
    """
    from scipy.integrate import simpson
    k2  = k**2
    out = np.empty((DA.shape[0], DB.shape[0]))
    for a in range(DA.shape[0]):
        out[a] = (2/np.pi)*simpson(k2[None,:]*DA[a][None,:]*DB, x=k, axis=-1)
    return out
    
def cl_from_deltas(k_grid,deltaA, deltaB, int_type='s'):
    """
    Compute an angular power spectrum from two radial transfer functions.
    
    Evaluate Cl = (2/pi)*integral dk k**2 Delta_A(k)Delta_B(k)
    over the supplied wavenumber grid.
    
    Parameters
    ----------
    k_grid : numpy.ndarray, shape (nk,)
        Increasing wavenumber grid in inverse Mpc.
    deltaA, deltaB : numpy.ndarray, shape (nk,)
        Radial transfer functions for the two tracers at the same multipole,
        evaluated on ``k_grid``.
    int_type : str, optional
        Integration method, case-insensitive. Use 'simpson', 'simp', or 's'
        for Simpson's rule, or 'trapezoid', 'trapz', 'trap', or 't' for the
        trapezoidal rule. 
        Default is 's'.
    
    Returns
    -------
    cl : float or None
        Angular power spectrum at the multipole represented by the input
        transfer functions. Returns None if ``int_type`` is unrecognized.
    """    
    integrand = (k_grid**2)*deltaA*deltaB    
    if int_type.lower() in ['simpson', 'simp','s']:
        from scipy.integrate import simpson
        return (2/np.pi)*simpson(integrand,x=k_grid)
    elif int_type.lower() in ['trapezoid', 'trapz','trap', 't']:
        return np.trapezoid(integrand,x=k_grid)*(2/np.pi)


def galaxy_bin_edges(pars, Np=1001):
    '''
    Photometric bin edges for the galaxy survey in pars (LSST or EUCLID)
    '''
    import cross_functions_theory as cxft
    survey = pars['survey'].upper()
    if survey == 'LSST':
        zr   = np.linspace(pars['z_min'], pars['z_max'], Np)
        nz   = cxft.nz_spec(pars=pars)
        dNdz = np.array([nz(z) for z in zr])
        return np.asarray(cxft.compute_equal_number_bounds_lsst(zr, dNdz, pars['nbins']))
    elif survey == 'EUCLID':
        return cxft.euclid_bin_edges(pars)        
    #elif survey == 'EUCLID':
        #edges = np.asarray(pars['zbin_edges'])
        #if edges.size-1 == int(pars['nbins']):
        #    return edges
        #return np.around(np.linspace(edges.min(), edges.max(), pars['nbins']), decimals=6)
    else:
        raise NameError('No bin-edge rule for survey {}'.format(pars['survey']))        

def bins_tag(bins):
    '''
    Compact, reversible tag for a list of bins: 
    Ex.: [0,1,2,5,7,8] -> '0to2-5-7to8'
    '''
    bins = sorted(set(int(b) for b in bins))
    runs, start, prev = [], bins[0], bins[0]
    for b in bins[1:]:
        if b == prev+1:
            prev = b
            continue
        runs.append((start, prev))
        start = prev = b
    runs.append((start, prev))
    return '-'.join(str(a) if a == b else '{}to{}'.format(a, b) for a, b in runs)
    
def hdf5_pathname(pathname, filename, prefix=None, suffix=None, ext='h5'):
    if prefix: filename = '_'.join((prefix, filename))
    if suffix: filename = '_'.join((filename, suffix))
    return os.path.join(pathname, '{}.{}'.format(filename, ext))

def hdf5_safe_attrs(d):
    '''
    h5py attrs cannot hold None/dicts: keep numbers and bools, stringify the rest
    d : dictionary
    rewrite the dictionary in order to avoid non-number/non-Bool values.
    '''
    out = {}
    for key, val in d.items():
        if isinstance(val, (bool, int, float, np.integer, np.floating)):
            out[key] = val
        else:
            out[key] = str(val)
    return out

def save_block_hdf5(pathname, cl, ells, datasets=None, symmetric=False, attrs=None, threshold=None):
    '''
    Save a block of angular power spectra to an HDF5 file.

    Write a 3D array Cl[field1, field2, ell] (e.g. HIxHI, COUNTxCOUNT or HIxCOUNT)
    together with the multipoles, optional extra datasets (bin edges,
    selected bins, ...) and metadata attributes (run settings).

    Parameters
    ----------
    pathname : str
        Full path of the output file, including the '.h5' extension.
        An existing file is overwritten.
    cl : numpy.ndarray, shape (#[field1], #[field2], nell)
        Angular power spectra for every pair of tracers (field1, field2) at each
        multipole. Rows follow the first tracer set, columns the second.
    ells : numpy.ndarray, shape (nell,)
        Multipoles matching the last axis of ``cl``.
    symmetric : bool, optional
        If True, the block is an auto block of a single tracer set
        (#[field1] == #[field2]) and is made exactly symmetric by averaging
        Cl[field1, field2] and Cl[field2, field1] at every multipole. This removes
        round-off differences from computing C_f1f2 and C_f2f1 separately;
        the diagonal is unchanged. Must be False for cross blocks between
        two different tracer sets (e.g. HIxCOUNT), even if #[field1] == #[field2].
        Default is False.
    datasets : dict, optional
        Extra arrays to store as datasets, ``{name: array}``, e.g.
        ``{'z_edges': z_edges, 'bins': bins}``. Default is None.
    attrs : dict, optional
        Scalars or strings to store as file attributes, ``{name: value}``,
        e.g. ``{'l_limber_switch': -1, 'axes': 'ch_i, ch_j, ell'}``.
        Default is None.
    threshold : float, optional
        If given, entries with |Cl| < threshold are set to zero before
        saving, matching the treatment of the .txt outputs.
        Default is None (no clipping).

    Returns
    -------
    pathname : str
        Path of the written file.

    Raises
    ------
    ValueError
        If ``symmetric`` is True and ``cl`` is not square in its first
        two axes.

    Notes
    -----
    File layout:
        /ell        (nell,)
        /cl         (#[field1], #[field2], nell)
        /<name>     one dataset per entry in ``datasets``
        attributes  one per entry in ``attrs``
    Read back with ``h5py.File(pathname, 'r')['cl'][()]``.
    '''
    import h5py
    #cl.transpose(1, 0, 2): swaps the first two axes, keep the third one
    if symmetric and (cl.shape[0]!=cl.shape[1]):
        raise ValueError('symmetric=True needs a square block, got shape {}'.format(cl.shape))
    if symmetric:
        cl = 0.5*(cl + cl.transpose(1, 0, 2))        
    #cl = 0.5*(cl + cl.transpose(1, 0, 2)) if cl.shape[0] == cl.shape[1] else cl
    if threshold is not None:
        cl = np.where(np.abs(cl)<threshold, 0.0, cl)
    with h5py.File(pathname, 'w') as f:
        f['ell'] = ells
        f['cl']  = cl
        for key, val in (datasets or {}).items(): f[key] = val       #creates a dataset
        for key, val in (attrs or {}).items():    f.attrs[key] = val #file-level attribute:small metadata
    return pathname        


def max_neighbour_corr(cl_block_l, offset=1):
    """
    Largest |r(i, i+offset)| in one ell-slice of an auto block.

    cl_block_l : (n, n) array, the block at a single multipole.
    Returns (rmax, i) where i is the first index of the pair.
    """
    d = np.sqrt(np.abs(np.diag(cl_block_l)))
    i = np.arange(cl_block_l.shape[0]-offset)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = cl_block_l[i, i+offset]/(d[i]*d[i+offset])
    r = np.nan_to_num(r,nan=0.0)
    k = int(np.argmax(np.abs(r)))
    return float(np.abs(r[k])), int(i[k])    

    