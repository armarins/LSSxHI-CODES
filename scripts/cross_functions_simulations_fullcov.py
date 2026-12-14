import numpy as np
import h5py, os
import re, shutil, json
import healpy as hp
from scipy.linalg import solve_triangular

def load_hdf5_block(path):
    """
    Path: to the HDF5 file
    Return:
        (cl[n_a, n_b, nell], ell, extra

    P.s.: extra is datasets dict) from a save_block_hdf5 file
    """
    with h5py.File(path, 'r') as f:
        cl    = f['cl'][()]
        ell   = f['ell'][()].astype(int)
        extra = {k: f[k][()] for k in f.keys() if k not in ('cl', 'ell')}
    return cl, ell, extra

def load_txt_cls(path):
    """
    Path: to the HDF5 file
    Return: 
        (cl[nrows, nell], ell)
    P.s.: col 0 = l, cols 1.. = Cl
    """
    data = np.atleast_2d(np.loadtxt(path).T)
    return data[1:], data[0].astype(int)

def load_h_block(path_h5, path_txt, full_h):
    cl_diag, ell_txt = load_txt_cls(path_txt)  # (M, nell)
    if full_h:
        C_h, ell, _  = load_hdf5_block(path_h5)
    else:
        M, nell = cl_diag.shape
        C_h    = np.zeros((M, M, nell))
        C_h[np.arange(M), np.arange(M), :] = cl_diag #diagonal only
        ell     = ell_txt
    return C_h, ell, cl_diag, ell_txt     

def load_g_block(path_h5, path_txt, bins, full_g):
    if full_g:
        C_g, ell, extra = load_hdf5_block(path_h5)
        bins_h5 = [int(b) for b in extra['bins']]
        if bins is None:
            bins = bins_h5
        else:
            if not set(bins) <= set(bins_h5):
                raise ValueError('bins {} not all in the theory run {}'.format(bins, bins_h5))
            idx = [bins_h5.index(b) for b in bins]
            C_g = C_g[np.ix_(idx, idx, np.arange(C_g.shape[2]))]
    elif bins is None:
        raise ValueError('bins cannot be None when full_gal=False')

    loaded   = [load_txt_cls(path_txt.format(b=b)) for b in bins]
    cl_diag  = np.vstack([c[0] for c, _ in loaded])   # (N, nell)
    ells_txt = [e for _, e in loaded]
    if not full_g:
        N, nell = cl_diag.shape
        C_g = np.zeros((N, N, nell))
        C_g[np.arange(N), np.arange(N), :] = cl_diag
        ell = ells_txt[0]
    return C_g, ell, bins, cl_diag, ells_txt         

def load_cross_block(path_txt, bins):
    cols, ells = [], []
    for b in bins:
        cl, ell = load_txt_cls(path_txt.format(b=b))  # (M,nell) for this bin
        cols.append(cl); ells.append(ell)
    C_x = np.stack(cols, axis=1) # (M,N,nell) #the galaxy bin is in the middle-axis
    return C_x, ells    


def limit_cross_channels(C_x, ch_min=None, ch_max=None):
    if ch_min is None or ch_max is None:
        return C_x
    M = C_x.shape[0]
    if not (1 <= ch_min <= ch_max <= M):
        raise ValueError('channel_min_corr/max_corr must satisfy 1 <= {} <= {} <= {} (1-based)'.format(ch_min, ch_max, M))        
    C_x = C_x.copy()
    C_x[:ch_min-1] = 0.0
    C_x[ch_max:]   = 0.0
    return C_x  

def check_inputs(C_h, C_g, C_x, ell_list, h_diag, g_diag, rtol=1e-5, atol=0.0):
    #M=number of HI channels
    #N=number of Gal bins
    ell0 = ell_list[0]
    for e in ell_list[1:]:
        if (e.shape!=ell0.shape) or (np.any(e!=ell0)):
            raise ValueError('ell grids differ between input files')
    if not np.array_equal(ell0, np.arange(ell0.size)):
        raise ValueError('ell must be 0..lmax contiguous (healpy indexes alms by ell)')

    M, N, nell = C_x.shape
    if C_h.shape!=(M,M,nell):
        raise ValueError('HIxHI {} vs HIxCOUNT {}'.format(C_h.shape, C_x.shape))
    if C_g.shape!=(N,N,nell):
        raise ValueError('COUNTxCOUNT {} vs HIxCOUNT {}'.format(C_g.shape, C_x.shape))
    
    if not np.allclose(np.einsum('iil->il', C_h) , h_diag, rtol=rtol, atol=atol):
        raise ValueError('diag(HIxHI) != HI_cl.txt')
    if not np.allclose(np.einsum('iil->il', C_g ), g_diag, rtol=rtol, atol=atol):
        raise ValueError('diag(COUNTxCOUNT) != COUNT_cl.txt')    


def assemble_sigma(C_h, C_g, C_x, sym_tol=1e-10):
    # [C_h] = (M,M,nell)
    # [C_g] = (N,N,nell)
    # [C_x] = (M,N,nell)
    # P.s.:the diagonal blocks are already symmetric
    M, N, nell = C_x.shape
    S = np.zeros((nell, M+N, M+N))
    S[:, :M, :M] = C_h.transpose(2, 0, 1)
    S[:, M:, M:] = C_g.transpose(2, 0, 1)
    S[:, :M, M:] = C_x.transpose(2, 0, 1)        # (nell, M, N)
    S[:, M:, :M] = C_x.transpose(2, 1, 0)        # (nell, N, M) = block transpose
    asym  = np.max( np.abs(S-S.transpose(0, 2, 1)) )
    scale = np.max(np.abs(S)) or 1.0
    if asym > sym_tol*scale:
        raise ValueError('Sigma not symmetric: max|S-S^T| = {:.3e}'.format(asym))
    return S        


def build_full_covariance(path_hxh, path_h_txt,
                          path_gxg, path_g_txt, path_hxg,
                          bins, full_h=True, full_g=True,
                          ch_min=None, ch_max=None, 
                          verbose=False):
    C_h, ell_h, h_diag, ell_htxt        = load_h_block(  path_hxh, path_h_txt,       full_h)
    C_g, ell_g, bins, g_diag, ells_gtxt = load_g_block(path_gxg, path_g_txt, bins, full_g)
    C_x, ells_x = load_cross_block(path_hxg, bins)
    C_x         = limit_cross_channels(C_x, ch_min, ch_max)

    check_inputs(C_h, C_g, C_x, [ell_h, ell_htxt, ell_g] + ells_gtxt + ells_x, h_diag, g_diag)
    Sigma = assemble_sigma(C_h, C_g, C_x) #Sigma = cov matrix

    M, N = C_h.shape[0], C_g.shape[0]
    if verbose:
        print('Sigma: nell={}, M={} HI channels, N={} galaxy bins {}'.format(Sigma.shape[0], M, N, bins))
    return Sigma, ell_h, M, N, bins    


def _eig_ratio(lam):#HELPER
    '''
    Signed ratio lam_min/max(|lam|)
    returns 0.0 if all eigenvalues are zero

    P.s.: dividing by np.max(np.abs(lam)) instead of lam.max() we guarantee:
    - if all eig<0 (e.g. SB = [[-0.2]] when N=1), we get -1.0 instead of (-0.2)/(-0.2) = +1.0.
    - if lam.max()==0 (e.g. [-0.2, 0.0] or [0.0, 0.0]), we get -1.0 or 0.0 instead of -inf / NaN.
    - for ordinary matrices with lambda_max>=|lambda_min| it matches lam.min()/lam.max() identically
    '''
    denom      = np.abs(lam)
    denom      = float(np.max(denom))
    denom_sign = float(lam.min()/denom) if denom > 0.0 else 0.0
    return denom_sign
    
def cholesky_stack(Sigma, ell, M, lmin=2, psd_fix='eigclip', jitter=1e-10, verbose=False):
    """
    M     : number of HI channels
    Sigma : (nell,n,n) covariance stack, HI first then galaxy (n=M+N)
    ell   : (nell) multipoles
    jitter: 
    returns 
        L (nell,n,n) with L@L.T==Sigma[l], and an info dict

    P.s.: (S)igna must be Positive Definite (PD) — that is, all of its eigenvalues must be strictly > 0
           In practice, empirical or noisy correlation matrices often end up slightly non-PD due to floating-point roundoff, sample noise, or collinear variables (giving zero or small negative eigenvalues).
           See more: cholesky_psd_triangular() function
    """
    nell, n, _ = Sigma.shape
    L          = np.zeros_like(Sigma)
    info = {'n_clip_hi'        : 0, 
            'n_clip_gal'       : 0, 
            'ell_clip_hi'      : [], 
            'ell_clip_gal'     : [],
            'worst_ratio_hi'   : 0.0, 
            'worst_ratio_gal'  : 0.0, 
            'max_rel_err'      : 0.0,
            'max_gal_auto_bias': 0.0,
            'gal_auto_bias_ell': [],           
           }    
    
    for il in range(nell):
        if ell[il]<lmin: continue #keep 0
        S   = Sigma[il]
        S   = 0.5*(S+S.T)  #force exact symmetry
        if not np.all(np.isfinite(S)):
            raise ValueError('non-finite Sigma at ell={}'.format(ell[il]))        
        dd  = np.diag(S).copy()
        #checking <0 or =0 values
        if np.any(dd<0):
            bad_idx = np.where(dd<0)[0]
            if psd_fix!='eigclip':
                raise ValueError('negative diagonal in Sigma at ell={} (indices {}, min={:.3e})'.format(ell[il], bad_idx.tolist(), dd.min()))
            # In eigclip mode, zero out the negative-variance field(s) at this ell
            S[bad_idx,:] = 0.0
            S[:,bad_idx] = 0.0
            dd[bad_idx]  = 0.0
            if verbose:
                print('WARNING: zeroed negative diagonal at ell={} (indices {})'.format(ell[il], bad_idx.tolist()))
        inactive_idx = np.where(dd==0)[0]
        if inactive_idx.size:
            scale   = float( np.max(np.abs(S)) ) #maximum general value
            off_max = float( np.max(np.abs(S[inactive_idx, :])) ) #maximum non-positive value
            if off_max>1e-15*scale:
                if psd_fix!='eigclip':
                    raise ValueError('zero diagonal with non-zero off-diagonal at ell={} '
                                     '(inactive indices {}, max|S|={:.3e})'.format(ell[il], inactive_idx.tolist(), off_max))
                S[inactive_idx, :] = 0.0
                S[:, inactive_idx] = 0.0                

        H  = 0 + np.where(dd[:M]>0)[0] # active HI   (indices 0..M-1)
        G  = M + np.where(dd[M:]>0)[0] # active gal  (indices M..M+N-1)
        if H.size==0 and G.size==0: continue
        dH, dG = np.sqrt(dd[H]), np.sqrt(dd[G]) #normalization for each sub-block
        R_h = S[np.ix_(H,H)]/np.outer(dH,dH) # HI-correlation matrix
        R_g = S[np.ix_(G,G)]/np.outer(dG,dG) # Gal-correlation matrix
        R_x = S[np.ix_(H,G)]/np.outer(dH,dG) # normalised cross, (|H|, |G|)
        np.fill_diagonal(R_h, 1.0); 
        np.fill_diagonal(R_g, 1.0)

        clipA, rA = False, 0.0
        if H.size:
            try:
                LAn = np.linalg.cholesky(R_h)
            except np.linalg.LinAlgError:
                rA  = np.linalg.eigvalsh(R_h)
                rA  = _eig_ratio(rA)
                if psd_fix != 'eigclip':
                    raise ValueError('C_HI not PD at ell={} (lam_min/lam_max = {:.2e}). '
                                     'Check the HIxHI input; use psd_fix=eigclip only for tests.'
                                     .format(ell[il], rA))
                clipA = True
                # repairing the FULL active corr-matrix, then split it back
                nH    = H.size
                R     = np.block([[R_h  ,R_x], 
                                  [R_x.T,R_g]])
                Rp, _ = project_corr_pd(R, jitter)
                R_h   = Rp[:nH, :nH] 
                R_g   = Rp[nH:, nH:]
                R_x   = Rp[:nH, nH:]
                LAn   = np.linalg.cholesky(R_h)
            if clipA:
                info['n_clip_hi'     ] += 1
                info['ell_clip_hi'   ].append(int(ell[il]))
                info['worst_ratio_hi'] = min(info['worst_ratio_hi'], rA)
        if H.size and G.size:#Eq A10
            Dn = solve_triangular(LAn, R_x, lower=True).T  #(|G|,|H|),normalised
        else:
            Dn = np.zeros((G.size, H.size))              
            
        if G.size: # G factorization #Schur-complement factorization
            SB = R_g - Dn@Dn.T
            SB = 0.5*(SB + SB.T)
            if not np.all(np.isfinite(SB)):
                raise ValueError('non-finite C_g - Delta.Delta^T at ell={}'.format(ell[il]))
            try:
                LBn, clipB, rB = np.linalg.cholesky(SB), False, 0.0
            except np.linalg.LinAlgError:
                lam = np.linalg.eigvalsh(SB)
                rB  = _eig_ratio(lam)
                if psd_fix!='eigclip':
                    raise ValueError('C_g - Delta.Delta^T not PD at ell={} (lam_min/max|lam| = {:.2e}). '
                                     'If full_hi/full_gal=False with non-Limber inputs, use full blocks; '
                                     'Use psd_fix=eigclip (only) for tests.'.format(ell[il], rB))
                clipB  = True
                lam, V = np.linalg.eigh(SB)
                lam_c  = np.clip(lam, 0.0, None)
                SBp    = (V*lam_c)@V.T                     # nearest PSD Schur complement
                SBp   += jitter*np.eye(SB.shape[0])        # strictly PD, so Cholesky works
                LBn    = np.linalg.cholesky(0.5*(SBp+SBp.T))
                # galaxy-side bias this repair adds, in correlation units: (SBp - SB)
                bias_g = np.diag(SBp - SB)                 # relative excess in each galaxy auto
                info['max_gal_auto_bias'] = max(info['max_gal_auto_bias'], float(bias_g.max()))
                info['gal_auto_bias_ell'].append([int(ell[il])] + bias_g.tolist())
            if clipB:
                info['n_clip_gal'     ] += 1
                info['ell_clip_gal'   ].append(int(ell[il]))
                info['worst_ratio_gal'] = min(info['worst_ratio_gal'], rB)                
        if H.size:
            L[il][np.ix_(H,H)] = dH[:,None]*LAn # L_A
        if G.size:
            L[il][np.ix_(G,H)] = dG[:,None]*Dn  # Delta
            L[il][np.ix_(G,G)] = dG[:,None]*LBn # L_B
        # L[il][H, G] is never written, so it stays exactly 0 
        act = np.concatenate((H, G)); d = np.sqrt(dd[act])
        La  = L[il][np.ix_(act, act)]
        err = np.max(np.abs(La@La.T - S[np.ix_(act, act)])/np.outer(d, d))
        info['max_rel_err'] = max(info['max_rel_err'], err)               
        
    if verbose:
        if info['n_clip_hi']==0:
            print('cholesky_stack for HI: {} ell needed eigclip;'
                  'max rel. reconstruction error = {:.2e}'.format(
                  info['n_clip_hi'], info['max_rel_err']))            
        else:
            print('cholesky_stack for HI: {} ell needed eigclip (worst lam_min/lam_max = {:.2e}); '
                  'max rel. reconstruction error = {:.2e}'.format(
                  info['n_clip_hi'], info['worst_ratio_hi'], info['max_rel_err']))

        print('cholesky_stack for Gal: {} ell needed eigclip (worst ratio {:.2e}); '
              'max galaxy auto bias {:.2%}'.format(
              info['n_clip_gal'], info['worst_ratio_gal'], info['max_gal_auto_bias']))        
        
    return L, info

def unit_alm(seed, lmax):
    '''
    csi_lm
    One complex Gaussian alm field with C_ell = 1 
    P.s.: lmax = n_ell-1
    '''
    np.random.seed(seed)
    return hp.synalm(np.ones(lmax + 1), lmax=lmax)    

def xi_lm(iseed, M, lmax, tax):
    nalm = hp.Alm.getsize(lmax)
    xi   = np.empty( (M, nalm),dtype=np.complex128 )
    for i in range(M):
        xi[i] = unit_alm(iseed + i*tax, lmax)
    return xi    

def apply_L(L, xi, lmax):
    """
    a_lm = L_l xi_lm
    -----------------
    L  : (nell, n_out, n_in) : one matrix per ell (can be a sub-block of the full L)
    xi : (n_in, nalm)        : unit noise
    returns (n_out, nalm) with a_lm = L_l xi_lm

    alm array construction
    for each m, l=m,m+1,..lmax valid multipoles 
    m=0: [ (0,0), (1,0), (2,0), ..., (lmax,0) ]   <- length: lmax + 1
    m=1: [ (1,1), (2,1), ..., (lmax,1) ]          <- length: lmax
    m=2: [ (2,2), ..., (lmax,2) ]                 <- length: lmax - 1
    ...    
    """
    alm_out = np.zeros((L.shape[1], xi.shape[1]), dtype=np.complex128)
    for m in range(lmax+1):
        #hp.Alm.getidx: index corresponding to (l,m) in an array alm up to lmax
        i0 = hp.Alm.getidx(lmax, m, m)#finds the start of the block for the current m (where l=m)
        i1 = i0+(lmax+1)-m # last array element. (lmax+1)-m:the count of l values from m to lmax
        #xi[:, i0:i1] grabs all l>=m for the current m
        #[ L[m:] ] = [ xi[:, i0:i1] ] = i1-i0 = (lmax+1)-m #length
        # 'lij,jl->il': alm_out[i,l] = SUM_j L[l,i,j] xi[j,l], forall l in [m,lmax]
        alm_out[:, i0:i1] = np.einsum('lij,jl->il', L[m:], xi[:, i0:i1])
    return alm_out    

def cls_auto(alms):
    # (n, nell)
    return np.vstack([hp.alm2cl(a) for a in alms])            

def cls_cross(alm_g, alm_h):
    # (M, nell), one galaxy bin    
    return np.vstack([hp.alm2cl(alm_g, a) for a in alm_h])     


def seed_sets(seed_h0, seed_g0, M, N, nreal, h_tax, g_tax, fixed_gal=True):
    '''
    All seeds the run will use: 
        HI: per realization and channel
        galaxy: fixed (old style) or not (new)
    '''    
    seed_h = [seed_h0 + i*h_tax + j for j in range(nreal) for i in range(M)]
    if fixed_gal:
        seed_g = [seed_g0 + b*g_tax for b in range(N)]
    else:
        seed_g = [seed_g0 + b*g_tax + j for j in range(nreal) for b in range(N)]
    return seed_h, seed_g    

def check_seeds(seed_h0, seed_g0, M, N, nreal, h_tax, g_tax, fixed_gal=True):
    '''
    seed_h0: initial HI seed
    seed_g0: initial Galaxy seed
    nreal: number of realizations
    M: number of channels
    N: number of bins
    h_tax: tax that HI seed increases
    g_tax: tax that Galaxy seed increases    
    '''
    if M<1 or N<1 or nreal<1:#basic seed-check
        raise ValueError('M, N, and nrealizations must be >= 1 (got M={}, N={}, nreal={})'.format(M, N, nreal))    
    seed_h, seed_g = seed_sets(seed_h0, seed_g0, M, N, nreal, h_tax, g_tax, fixed_gal)
    h_set , g_set  = set(seed_h), set(seed_g)
    #checking
    if len(h_set)!=M*nreal:
        raise ValueError('HI seeds repeat: {} draws but {} distinct seeds '
                         '(need channel_tax >= nrealizations = {})'.format(M*nreal, 
                                                                           len(h_set), nreal))
    n_g = N if fixed_gal else N*nreal
    if len(g_set) != n_g:
        raise ValueError('galaxy seeds repeat ({} draws, {} distinct); '
                         'need gal_tax >= nrealizations when fixed_gal_seed=False'.format(n_g, len(g_set)))

    common = h_set & g_set    #overlap
    if common:
        raise ValueError('{} galaxy seeds also used by HI, e.g. {}'.format(len(common), 
                                                                           sorted(common)[:5]))
    if min(min(seed_h), min(seed_g))<0:    #basic
        raise ValueError('negative seed: np.random.seed needs seeds >= 0')
    if max(max(seed_h), max(seed_g))>2**32-1: #basic
        raise ValueError('seed exceeds 2**32 - 1 (np.random.seed limit)')        
    return True    

def cholesky_psd_triangular(R, jitter=1e-12):
    '''
    [deprecated--not used anymore]    
    Lower-triangular factor of R. 
    if R is not positive-defined (PD), 
    project it to the nearest PSD correlation matrix first. 
    Returns:
        (L, clipped, lam_ratio)

    P.s.: R matrix must be Positive Definite (PD) — that is, all of its eigenvalues must be strictly > 0
          In practice, we try to obtain the R-Cholesky decomposition. 
          If that fails, we repair R into a valid, strictly PD correlation matrix Rp, compute L while reporting whether a repair happened (clipped) and how severe the non-PD error was (lam_ratio).        

    ratio: 
        - around -1e-15: harmless floating-point noise
        - around -0.1 or worse: R was genuinely non-PSD, so projecting it will noticeably alter the matrix.
    P.s.:
        PD:  Positive Definite
        PSD: Positive Semi-Definite
    '''
    try:
        return np.linalg.cholesky(R), False, 0.0
    except np.linalg.LinAlgError:
        lam, V = np.linalg.eigh(R)
        ratio  = lam.min()/lam.max() #measures how badly broken R was before repair ()
        #np.clip(lam, 0, None) imposes a floor at 0 (all lam<0 is set 0) and no ceiling
        Rp     = (V*np.clip(lam, 0, None))@V.T # PSD projection (replaces eig<0 with 0 and reconstructs the matrix)
        dp     = np.sqrt(np.diag(Rp))
        #raising eig<0 up to 0 increases the matrix-trace and pushes the diag entries of Rp slightly above 1. Since a corr- matrix must have 1s on its diagonal, the below procedure rescales Rp the exact same way we convert a covariance matrix into a corr-matrix
        Rp     = Rp/np.outer(dp, dp)  # back to unit diagonal
        Rp    += jitter*np.eye(R.shape[0]) # clipped => singular; nudge. Make sure that eig>~0.
        return np.linalg.cholesky(Rp), True, ratio    

def psd_report(Sigma, ell, lmin=2):
    '''
    Per-ell lam_min / max(|lam|) of the normalised covariance Sigma.
    Checks positive-definiteness for all ell >= lmin before factorizing.
    '''
    use = ell>=lmin
    if not np.any(use):
        raise ValueError('no multipoles with ell >= lmin={} (lmax={})'.format(lmin, ell.max()))
    ell_use       = ell[use]
    S_use         = Sigma[use]
    n_ell         = ell_use.size
    ratio         = np.empty(n_ell, dtype=float)
    n_neg_diag    = 0
    n_bad_offdiag = 0

    for k in range(n_ell):
        S = 0.5*(S_use[k]+S_use[k].T) #symmetric
        if not np.all(np.isfinite(S)):
            raise ValueError('non-finite Sigma at ell={}'.format(ell_use[k]))
        dd = np.diag(S)
        if np.any(dd<0): n_neg_diag+=1
        # Normalize by sqrt(|diag|) so positive diagonals -> +1 and negative diagonals -> -1
        scale = np.where(dd!=0, np.sqrt(np.abs(dd)), 1.0)
        R     = S/np.outer(scale, scale) #R_l^{ij} = C_l^{ij} / sqrt( C_l^{ii} x C_l^{jj})
        pos   = dd>0
        if np.any(pos):
            idx        = np.where(pos)[0]
            R[idx,idx] = 1.0
        # Handle zero-diagonal rows: cleanly inactive rows -> +1 (no fake 0 eigenvalue);
        # zero diagonal with non-zero off-diagonal -> keep 0 on diag so eigvalsh flags it (< 0)
        zero_idx = np.where(dd==0)[0]
        if zero_idx.size:
            s_max       = float(np.max(np.abs(S)))
            has_bad_off = False
            for i in zero_idx:
                if float(np.max(np.abs(S[i,:]))) <= 1e-15*s_max:
                    R[i,:] = 0.0
                    R[:,i] = 0.0
                    R[i,i] = 1.0
                else:
                    has_bad_off = True
            if has_bad_off:
                n_bad_offdiag += 1
        ratio[k] = _eig_ratio(np.linalg.eigvalsh(R))

    bad       = ratio<=0.0 #matches np.linalg.cholesky (strictly PD)
    n_non_psd = int( (ratio<-1e-10).sum() )
    return {
        'n_bad'        : int(bad.sum()),
        'n_non_psd'    : n_non_psd,
        'n_neg_diag'   : int(n_neg_diag),
        'n_bad_offdiag': int(n_bad_offdiag),
        'n_ell'        : int(n_ell),
        'ell_bad'      : ell_use[bad],
        'worst_ratio'  : float(ratio.min()),
        'worst_ell'    : int(ell_use[np.argmin(ratio)]),
    }    

def project_corr_pd(R, jitter=1e-10):
    '''
    Nearest-ish positive definite correlation matrix to R.
    Clips negative eigenvalues to 0, restores the unit diagonal,
    then adds jitter*I and restores the unit diagonal again, so the
    result is strictly PD (Cholesky always succeeds).
    Returns 
        (Rp, lam_ratio) 
    P.s.: 
        lam_ratio = lam_min/lam_max of the input R.
        
    '''
    Rsym   = 0.5*(R+R.T)
    lam, V = np.linalg.eigh(Rsym)
    ratio  = _eig_ratio(lam)
    Rp     = ( V*np.clip(lam,0.0,None) )@V.T
    d      = np.sqrt(np.diag(Rp))  
    Rp     = Rp/np.outer(d, d)
    Rp    += jitter*np.eye(R.shape[0])
    d      = np.sqrt(np.diag(Rp))  
    Rp     = Rp/np.outer(d, d)
    return 0.5*(Rp + Rp.T), ratio

