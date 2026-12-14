#sys.path.insert(1, os.getcwd())
import os, sys, time, h5py
from copy import deepcopy as dcopy
import cross_functions_theory              as cxft
import cross_functions_simulations         as cxfs
import cross_functions_simulations_fullcov as cxff
import handling_data   as hdata
import numpy as np
import healpy as hp
#import pandas as pd
#import camb
#from   camb import model, initialpower
import json
import argparse
import warnings
warnings.filterwarnings("ignore")
#####################################################################################################
#####################################################################################################

#####################################################################################################
# Check the python version and import configparser
#####################################################################################################
if sys.version_info[0]==2:
	import ConfigParser
	config = ConfigParser.RawConfigParser()
elif sys.version_info[0]==3:
	import configparser
	config = configparser.ConfigParser()

#####################################################################################################
###################################################################
# This part is for extracting information from parameters.ini file
###################################################################
timei       = time.time()
PATH        = os.path.dirname(os.path.abspath(__file__))#'/data/AMARINS/LSSxHI-CODES/scripts'
INI         = "generating_APS_simulations_fullcov.ini"
name_params = os.path.join(PATH,INI)
config.read(name_params)
#General
verbose = config.getboolean("General","verbose")
project = config.get(       "General","project")

#PATHs
filepath_f1           = config.get("PATH","filepath_HI"          )
filepath_f2           = config.get("PATH","filepath_COUNT"       )
filepath_f1f1         = config.get("PATH","filepath_HIxHI"       )
filepath_f2f2         = config.get("PATH","filepath_COUNTxCOUNT" )
filepath_f1f2         = config.get("PATH","filepath_HIxCOUNT"    )
filepath_foregrounds  = config.get("PATH","filepath_foregrounds" )
filepath_mask         = config.get("PATH","filepath_mask"        )

pathout               = config.get("PATH","pathout")
prefix                = config.get("PATH","prefix" )
suffix                = config.get("PATH","suffix" )

#Covariance
full_hi              = config.getboolean("Covariance","full_hi"                )
full_gal             = config.getboolean("Covariance","full_gal"               )
bins                 = config.get(       "Covariance","bins"                   )
nbins_tot            = config.getint(    "Covariance","nbins_tot"              )
lmin_sim             = config.getint(    "Covariance","lmin_sim"               )
psd_fix              = config.get(       "Covariance","psd_fix"                )
allow_diag_nonlimber = config.getboolean("Covariance","allow_diag_nonlimber"   )

#Contaminants
add_foregrounds = config.getboolean("Contaminants","add_foregrounds")
apply_mask      = config.getboolean("Contaminants","apply_mask")

#Simulations
nrealizations               = config.getint(    "Simulations","nrealizations"              )
seed0                       = config.getint(    "Simulations","seed0"                      )
limited_correlated_channels = config.getboolean("Simulations","limited_correlated_channels")
channel_min_corr            = config.getint(    "Simulations","channel_min_corr"           )
channel_max_corr            = config.getint(    "Simulations","channel_max_corr"           )
channel_tax                 = config.getint(    "Simulations","channel_tax"                )
save_format                 = config.get(       "Simulations","save_format"                )
fixed_gal_seed              = config.getboolean("Simulations","fixed_gal_seed"             )
gal_tax                     = config.getint(    "Simulations","gal_tax"                    )
existing_project            = config.get(       "Simulations","existing_project"           )
alm_dtype                   = config.get(       "Simulations","alm_dtype"                  )
save_alm_split              = config.getboolean("Simulations","save_alm_split"             )
###############################################################################
# You can modify any options in the parameters.ini file by the command terminal
###############################################################################
parser = argparse.ArgumentParser(description='Modify by the command terminal parameters in {} file'.format(INI))

#PATHs
parser.add_argument('--verbose'  , type=hdata.str2bool, dest = 'verbose'  , default = verbose   , help = 'Enable verbose output (True/False).'       )
parser.add_argument('--project'  , action = 'store'   , dest = 'project'  , default = project   , help = 'Project name to be used as directory name.')

#Cosmology
parser.add_argument('--filepath_f1'         , action = 'store', dest = 'filepath_f1'         , default = filepath_f1         , help = '')
parser.add_argument('--filepath_f2'         , action = 'store', dest = 'filepath_f2'         , default = filepath_f2         , help = '')
parser.add_argument('--filepath_f1f1'       , action = 'store', dest = 'filepath_f1f1'       , default = filepath_f1f1       , help = '')
parser.add_argument('--filepath_f2f2'       , action = 'store', dest = 'filepath_f2f2'       , default = filepath_f2f2       , help = '')
parser.add_argument('--filepath_f1f2'       , action = 'store', dest = 'filepath_f1f2'       , default = filepath_f1f2       , help = '')
parser.add_argument('--filepath_foregrounds', action = 'store', dest = 'filepath_foregrounds', default = filepath_foregrounds, help = '')
parser.add_argument('--filepath_mask'       , action = 'store', dest = 'filepath_mask'       , default = filepath_mask       , help = '')
parser.add_argument('--pathout'             , action = 'store', dest = 'pathout'             , default = pathout             , help = '')
parser.add_argument('--prefix'              , action = 'store', dest = 'prefix'              , default = prefix              , help = '')
parser.add_argument('--suffix'              , action = 'store', dest = 'suffix'              , default = suffix              , help = '')

parser.add_argument('--full_hi'             , action = 'store', dest = 'full_hi'             , default = full_hi             , help = '', type=hdata.str2bool)
parser.add_argument('--full_gal'            , action = 'store', dest = 'full_gal'            , default = full_gal            , help = '', type=hdata.str2bool)
parser.add_argument('--bins'                , action = 'store', dest = 'bins'                , default = bins                , help = '')
parser.add_argument('--nbins_tot'           , action = 'store', dest = 'nbins_tot'           , default = nbins_tot           , help = '', type=int)
parser.add_argument('--lmin_sim'            , action = 'store', dest = 'lmin_sim'            , default = lmin_sim            , help = '', type=int)
parser.add_argument('--psd_fix'             , action = 'store', dest = 'psd_fix'             , default = psd_fix             , help = '')

parser.add_argument('--allow_diag_nonlimber', action = 'store', dest = 'allow_diag_nonlimber', default = allow_diag_nonlimber, help = '', type=hdata.str2bool)

parser.add_argument('--add_foregrounds'     , action = 'store', dest = 'add_foregrounds', default = add_foregrounds, help = '', type=hdata.str2bool)
parser.add_argument('--apply_mask'          , action = 'store', dest = 'apply_mask'     , default = apply_mask     , help = '', type=hdata.str2bool)

parser.add_argument('--nrealizations', action = 'store', dest = 'nrealizations', default = nrealizations, help = '', type=int)
parser.add_argument('--seed0'        , action = 'store', dest = 'seed0'        , default = seed0        , help = '', type=int)

parser.add_argument('--limited_correlated_channels', action = 'store', dest = 'limited_correlated_channels', default = limited_correlated_channels , help = '', type=hdata.str2bool)
parser.add_argument('--channel_min_corr'           , action = 'store'   , dest = 'channel_min_corr'           , default = channel_min_corr            , help = '', type=int)
parser.add_argument('--channel_max_corr'           , action = 'store'   , dest = 'channel_max_corr'           , default = channel_max_corr            , help = '', type=int)
parser.add_argument('--channel_tax'                , action = 'store'   , dest = 'channel_tax'                , default = channel_tax                 , help = '', type=int)
parser.add_argument('--save_format'                , action = 'store'   , dest = 'save_format'                , default = save_format                 , help = '')
parser.add_argument('--fixed_gal_seed'             , action = 'store'   , dest = 'fixed_gal_seed'             , default = fixed_gal_seed              , help = '', type=hdata.str2bool)
parser.add_argument('--gal_tax'                    , action = 'store'   , dest = 'gal_tax'                    , default = gal_tax                     , help = '', type=int)
parser.add_argument('--existing_project'           , action = 'store'   , dest = 'existing_project'           , default = existing_project            , help = '')
parser.add_argument('--alm_dtype'                  , action = 'store'   , dest = 'alm_dtype'                  , default = alm_dtype                   , help = '')
parser.add_argument('--save_alm_split'             , action = 'store'   , dest = 'save_alm_split'             , default = save_alm_split              , help = '', type=hdata.str2bool)

arguments = parser.parse_args()
###############################################################################
# Variables
###############################################################################
verbose   = bool(arguments.verbose)
project   = str(arguments.project)

filepath_f1          = str(arguments.filepath_f1)
filepath_f2          = str(arguments.filepath_f2)
filepath_f1f1        = str(arguments.filepath_f1f1)
filepath_f2f2        = str(arguments.filepath_f2f2)
filepath_f1f2        = str(arguments.filepath_f1f2)
filepath_foregrounds = str(arguments.filepath_foregrounds)
filepath_mask        = str(arguments.filepath_mask)

pathout = str(arguments.pathout)
prefix  = str(arguments.prefix)
suffix  = str(arguments.suffix)

full_hi              = bool(arguments.full_hi)
full_gal             = bool(arguments.full_gal)
bins                 = str(arguments.bins)
nbins_tot            = int(arguments.nbins_tot)
lmin_sim             = int(arguments.lmin_sim)
psd_fix              = str(arguments.psd_fix)
allow_diag_nonlimber = bool(arguments.allow_diag_nonlimber)

add_foregrounds = bool(arguments.add_foregrounds)
apply_mask      = bool(arguments.apply_mask)

nrealizations   = int(arguments.nrealizations)
seed0           = int(arguments.seed0)

limited_correlated_channels = bool(arguments.limited_correlated_channels)

if limited_correlated_channels:
    channel_min_corr = int(arguments.channel_min_corr)
    channel_max_corr = int(arguments.channel_max_corr)
else:
    channel_min_corr = None
    channel_max_corr = None

channel_tax      = int(arguments.channel_tax)
fixed_gal_seed   = bool(arguments.fixed_gal_seed)
save_format      = str(arguments.save_format)
gal_tax          = int(arguments.gal_tax)
existing_project = str(arguments.existing_project)
alm_dtype        = str(arguments.alm_dtype)
save_alm_split   = bool(arguments.save_alm_split)
############################################################################################
#####################################################################################################
if prefix=="":
    prefix=None
if suffix=="":
    suffix=None
if bins.strip().lower() == 'all':
    bins = None if full_gal else hdata.parse_bins('all', nbins_tot)
else:
    bins = hdata.parse_bins(bins, nbins_tot)    
#####################################################################################################################################################################
#####################################################################################################################################################################
params_general = {'verbose':verbose,
                  'project':project}


params_path = {'filepath_f1'         : filepath_f1,
               'filepath_f2'         : filepath_f2,
               'filepath_f1f1'       : filepath_f1f1,
               'filepath_f2f2'       : filepath_f2f2,
               'filepath_f1f2'       : filepath_f1f2,               
               'filepath_foregrounds': filepath_foregrounds,
               'filepath_mask'       : filepath_mask,
               'pathout'             : pathout, 
               'prefix'              : prefix,
               'suffix'              : suffix
              }

params_sims = {'add_foregrounds' :add_foregrounds,
               'apply_mask'      :apply_mask,
               'nrealizations'   :nrealizations,
               'seed0'           :seed0,
               'limited_correlated_channels':limited_correlated_channels,
               'channel_min_corr':channel_min_corr,
               'channel_max_corr':channel_max_corr,
               'channel_tax'     :channel_tax,
               #new
               'bins'            : bins, 
               'nbins_tot'       : nbins_tot,                
               'full_hi'         :full_hi,
               'full_gal'        :full_gal,               
               'lmin_sim'        :lmin_sim,
               'psd_fix'         :psd_fix.lower(),    
               'fixed_gal_seed'  :fixed_gal_seed,
               'gal_tax'         :gal_tax,
               'allow_diag_nonlimber':allow_diag_nonlimber,   
               'existing_project':existing_project.lower(),
               'save_format'     :save_format.lower(),               
               'alm_dtype'       :alm_dtype.lower(), 
               'save_alm_split'  :save_alm_split,
               }
del verbose, filepath_f1, filepath_f2, filepath_f1f1, filepath_f2f2, filepath_f1f2, filepath_foregrounds, filepath_mask, pathout, prefix, suffix
del add_foregrounds, apply_mask, nrealizations, seed0, channel_min_corr, channel_max_corr, limited_correlated_channels
del full_hi, full_gal, bins, nbins_tot, lmin_sim, psd_fix, save_format, gal_tax,allow_diag_nonlimber,existing_project,fixed_gal_seed,alm_dtype,save_alm_split
#####################################################################################################
#####################################################################################################
#if params_general['verbose']:
if 1:
    print('\n------------------------------------------------------------------')
    print('Starting to produce the simulated correlated-fields')
    print('------------------------------------------------------------------\n')

#print(params_sims)
if params_sims['full_hi'] != params_sims['full_gal']:
    raise ValueError('use full_hi = full_gal (both True or both False)')
if params_sims['existing_project'] not in ('refuse', 'clean_extra', 'wipe'):
    raise ValueError('The used existing_project variable is not accepted.'
                     'Use one of the following options: '
                     'refuse, clean_extra, wipe'
                    )

if params_sims['save_format'] not in ('txt', 'h5'):
    raise ValueError("save_format must be 'txt' or 'h5'")
    
if params_sims['alm_dtype'] not in ('complex128', 'complex64'):
    raise ValueError("alm_dtype must be 'complex128' or 'complex64'")  
if params_sims['save_format'] == 'h5' \
   and params_sims['alm_dtype'] == 'complex64' \
   and params_sims['fixed_gal_seed'] \
   and not params_sims['save_alm_split']: 
    print('WARNING: alm_dtype=complex64 with fixed_gal_seed=True and save_alm_split=False; '
          'later reconstructing alm_kappa_corr via subtraction may lose precision on weak correlations.')    
if params_sims['add_foregrounds'] or params_sims['apply_mask']:
    raise NotImplementedError('add_foregrounds and apply_mask are not implemented in fullcov simulations yet.')
if params_sims['nrealizations']<1:
    raise ValueError('nrealizations must be >= 1')
if params_sims['lmin_sim']<0:
    raise ValueError('lmin_sim must be >= 0')    
####################################################################################################################################
# Sigma = c0v
Sigma, ell, M, N, bins = cxff.build_full_covariance(
        path_hxh=params_path['filepath_f1f1'], path_h_txt=params_path['filepath_f1'],
        path_gxg=params_path['filepath_f2f2'], path_g_txt=params_path['filepath_f2'],
        path_hxg=params_path['filepath_f1f2'],
        bins=params_sims['bins'], 
        full_h=params_sims['full_hi'], full_g=params_sims['full_gal'],
        ch_min=params_sims['channel_min_corr'], 
        ch_max=params_sims['channel_max_corr'],
        verbose=params_general['verbose'])
lmax = int(ell.max())
params_sims['bins'] = bins.copy()

# Positive Semi-Definite (PSD) guard
diag_mode = not (params_sims['full_hi'] and params_sims['full_gal']) #if one is False for full, the diag_mode will be True.
rep       = cxff.psd_report(Sigma, ell, lmin=params_sims['lmin_sim'])
print('PSD check: {}/{} ell non-PD, worst lam ratio {:.2e} at ell {}'.format(rep['n_bad'], 
                                                                             rep['n_ell'], 
                                                                             rep['worst_ratio'], 
                                                                             rep['worst_ell']))       


if params_sims['psd_fix'] not in ('raise', 'eigclip'):
    raise ValueError("psd_fix must be 'raise' or 'eigclip', got {!r}".format(params_sims['psd_fix']))        
    
if rep['n_bad']>0:
    if diag_mode and not params_sims['allow_diag_nonlimber']:
        raise ValueError('Diagonal covariance mode (full_hi={}, full_gal={}) is '
                         'inconsistent with these inputs. Use full blocks, or '
                         'allow eigclip on non-positive-definite diagonal mode.'.format(
                         params_sims['full_hi'], params_sims['full_gal']))
    if params_sims['psd_fix']=='raise':
        raise ValueError('Sigma non-PD at {} ell; see PSD check above'.format(rep['n_bad']))
    print('WARNING: eigclip will modify Sigma at {} ell'.format(rep['n_bad']))
print('PSD check done.')
del diag_mode
##########################################################
# L-matrix
L, chol_info = cxff.cholesky_stack(Sigma=Sigma, ell=ell, M=M,
                                   lmin   =params_sims['lmin_sim'],
                                   psd_fix=params_sims['psd_fix'], 
                                   verbose=params_general['verbose'])

# seeds
params_sims['seed_hi'] = params_sims['seed0']
if params_sims['fixed_gal_seed'] and (N==1) and (params_sims['seed0']>=2002):
    params_sims['seed_kunc'] = params_sims['seed0'] - 2002  # legacy single-bin compatibility
else:
    params_sims['seed_kunc'] = params_sims['seed0'] + M*params_sims['channel_tax']
# seed-check
cxff.check_seeds(seed_h0   = params_sims['seed_hi'],
                 seed_g0   = params_sims['seed_kunc'],
                 M=M, N=N,
                 nreal     = params_sims['nrealizations'],
                 h_tax     = params_sims['channel_tax'],
                 g_tax     = params_sims['gal_tax'],
                 fixed_gal = params_sims['fixed_gal_seed'],
                )
if params_general['verbose']:
    n_g = N if params_sims['fixed_gal_seed'] else N * params_sims['nrealizations']
    print('seeds OK: {} HI + {} galaxy seeds, all distinct'.format(M*params_sims['nrealizations'], n_g))

cov_info = { 'inputs': {k: params_path[k] for k in ['filepath_f1', 'filepath_f2', 
                                                    'filepath_f1f1', 'filepath_f2f2', 
                                                    'filepath_f1f2']},
             'structure': {'M': M, 'N': N, 
                           'bins': bins, 
                           'lmax': lmax,
                           'full_hi' : params_sims['full_hi'], 
                           'full_gal': params_sims['full_gal'],
                           'allow_diag_nonlimber': params_sims['allow_diag_nonlimber']
                          },
    'psd_report': rep,
    'chol_info' : chol_info,
    'seeds': {k: params_sims[k] for k in ['seed0', 'seed_hi', 'seed_kunc', 
                                          'channel_tax', 'gal_tax', 
                                          'nrealizations','fixed_gal_seed']},
    'settings': {k: params_sims[k] for k in ['lmin_sim', 'psd_fix',
                                             'limited_correlated_channels', 
                                             'channel_min_corr', 
                                             'channel_max_corr',
                                             'save_format','alm_dtype','save_alm_split'
                                             ]},             
           }
cov_info['status'] = 'running'

nalm   = hp.Alm.getsize(lmax)
xi     = np.empty( (M+N,nalm), dtype=np.complex128)
if params_sims['fixed_gal_seed']:
    xi[M:] = cxff.xi_lm(params_sims['seed_kunc'], N, lmax, params_sims['gal_tax']) #fixed

L_delta = L[:, M:, :M]            # DELTA_lm (Eq A7): maps HI noise into the galaxy alms
l_all, m_all = hp.Alm.getlm(lmax) # once; replaces the slow list comprehensions in the old body
###############################################################################################
# PREPARING FOLDER        #######
#################################
project_dirpath = os.path.join(params_path[   'pathout'], 
                               params_general['project'])
hdata.prepare_project_dir(project_dir = project_dirpath, 
                         cov_info    = cov_info,
                         sims_info   = params_sims,
                         verbose     = params_general['verbose'])
os.makedirs(project_dirpath, exist_ok=True)
info_path  = os.path.join(project_dirpath, 'covariance_info.json')
fixed_path = os.path.join(project_dirpath, 'fixed_fields.h5')
if not (params_sims['fixed_gal_seed'] and params_sims['save_format'] == 'h5') and os.path.exists(fixed_path):
    os.remove(fixed_path)
if not (params_sims['fixed_gal_seed'] and params_sims['save_format'] == 'txt'):
    for fname in os.listdir(project_dirpath):
        if 'alm_kappa_uncorr_' in fname and fname.endswith('.txt'):
            os.remove(os.path.join(project_dirpath, fname))    
    
with open(info_path, 'w') as f:
    json.dump(hdata._to_json(cov_info), f, indent=2)
params_general['project_dirpath']=project_dirpath
params_general['info_path']      =info_path

if params_sims['fixed_gal_seed']:
    alm_unc_fixed = cxff.apply_L(L[:,M:,M:],xi[M:],lmax)# (N, nalm), identical in every realization
    if params_sims['save_format']=='h5':
        hdata.save_project_h5(fixed_path,
                              alm_unc_fixed, l_all, m_all, ell, 
                              bins, M, N, lmax,
                              dtype=params_sims['alm_dtype'])
    else:
        header = ("[1] l, [2] m, [>3] alm [multipoles, galaxy bins {}] "
                  "|| {} fixed_gal_seed || seed-kappa-uncorr {}").format(bins, 
                                                                         project,
                                                                         params_sims['seed_kunc'])
        for ialm_mat, ialm_data in zip([np.vstack((l_all,m_all,alm_unc_fixed.real)),
                                        np.vstack((l_all,m_all,alm_unc_fixed.imag))],
                                       ['real', 'imag']):
            pathname = cxfs.savedata_from_dict(
                Cl_      = ialm_mat,
                filename='_'.join(('alm_kappa_uncorr', ialm_data)),
                path     = os.path.normpath(project_dirpath),
                prefix   = params_path['prefix'],
                suffix   = params_path['suffix'],
                header   = header,
                alm_data = ialm_data,
                clear    = False,
                verbose  = params_general['verbose'],
            )
            if params_general['verbose']:
                print('alm uncorrelated (fixed gal seed). saving at: {}'.format(pathname))        

del project_dirpath, info_path, fixed_path 
###############################################################################################  
# LOOP        ###################
#################################
if 1:
    print('\n------------------------------------------------------------------')
    print('Starting to produce Angular Power Spectrum theoretical simulations')
    print('------------------------------------------------------------------\n')
for jsim in range(params_sims['nrealizations']):
    _sim_     = 'sim{}'.format(jsim)
    seed_hi   = params_sims['seed_hi'] + jsim
    seed_kunc = params_sims['seed_kunc'] + (0 if params_sims['fixed_gal_seed'] else jsim)
    xi[:M]    = cxff.xi_lm(seed_hi,M,lmax,params_sims['channel_tax']) #xi_hi
    if not params_sims['fixed_gal_seed']:
        xi[M:] = cxff.xi_lm(seed_kunc, N, lmax, params_sims['gal_tax'])    

    alm      = cxff.apply_L(L,xi,lmax) # (M+N, nalm)
    alm_hi   = alm[ :M] #alm 0 to M-1
    alm_gal  = alm[M: ] #alm M to M+N-1
    if params_sims['save_alm_split']:
        if params_sims['fixed_gal_seed']:
            alm_corr = alm_gal-alm_unc_fixed
        else:
            alm_corr = cxff.apply_L(L_delta,xi[:M],lmax)        
    #--------------------------------------------    
    cl_hi    = cxff.cls_auto(alm_hi)
    cl_gal   = cxff.cls_auto(alm_gal)
    cl_cross = np.stack([cxff.cls_cross(alm_gal[b], alm_hi) for b in range(N)])   # (N, M, nell)            
    sim_d = {'l'               : ell,
             'seed_hi'         : seed_hi,
             'seed_kunc'       : seed_kunc,
             'alm_hi_sim'      : alm_hi,
             'alm_kappa_sim'   : alm_gal,
             'cl_hi_sim'       : cl_hi,
             'cl_kappa_sim'    : cl_gal,
            # 'cl_cross_sim'    : cl_cross
            }
    if params_sims['save_alm_split']:
        sim_d['alm_kappa_corr'] = alm_corr
    # SAVING
    params_path['pathout_dir'] = os.path.join(params_path['pathout'], '{ID}/{s}'.format(ID=project, s=_sim_))
    cxfs.verification_dir(dirname=_sim_,
                          path=params_general['project_dirpath'],
                          clear=True)    
    if params_sims['save_format']=='h5':
        pathname_sim = os.path.join(params_general['project_dirpath'], _sim_, 'sim.h5')
        if params_general['verbose']:
            print('{}. saving at: {}'.format(_sim_, pathname_sim) )	        
        hdata.save_sim_h5(pathname_sim,
                          alm_hi, alm_gal, cl_hi, cl_gal, cl_cross, ell,
                          seed_hi, seed_kunc, bins=params_sims['bins'],
                          dtype=params_sims['alm_dtype'],
                          alm_corr=alm_corr if params_sims['save_alm_split'] else None)
    else:   
        if N == 1:
            sim_d['cl_cross_sim'] = cl_cross[0]
        else:
            for b, gb in enumerate(params_sims['bins']):
                sim_d['cl_cross_sim_bin{}'.format(gb)] = cl_cross[b]        
        for _var_ in sim_d.keys():
            if ('cl' in _var_) or ('cross' in _var_):
                header  = "[1] l, [>2] Cl [multipoles, redshift/frequency bins] || {ID} simulation {s}"
                header += " || seed-hi {seedhi} ||  seed-kappa-uncorr {seedk} "
                header  = header.format(ID=project, s=_sim_, seedhi= sim_d['seed_hi'], seedk =sim_d['seed_kunc'])            
                
                cl_ = np.vstack(( sim_d['l'] , sim_d[_var_] ))
                pathname = cxfs.savedata_from_dict(Cl_=cl_,  filename=_var_, 
                                                   path=params_path['pathout_dir'], prefix=params_path['prefix'],
                                                   suffix=params_path['suffix'], 
                                                   header=header, clear=False, verbose=params_general['verbose'])
                if params_general['verbose']:
                    print('{}. saving at: {}'.format(_sim_, pathname) )	
            ########
            #### ALM            
            elif 'alm' in _var_:
                a = sim_d[_var_]
                alm_matrix_isim_real = np.vstack((l_all, m_all, a.real))
                alm_matrix_isim_imag = np.vstack((l_all, m_all, a.imag))
            ##########################################################################
                header   =  "[1] l, [2] m, [>3] alm [multipoles, redshift/frequency bins] || {ID} simulation {s}".format(ID=project, s=_sim_)
                for i, (ialm_matrix_isim, ialm_data) in enumerate(zip([alm_matrix_isim_real, alm_matrix_isim_imag], 
                                                                      ['real', 'imag'])):
                    pathname = cxfs.savedata_from_dict(Cl_=ialm_matrix_isim,  filename='_'.join(( _var_, ialm_data )), 
                                                          path=params_path['pathout_dir'],prefix=params_path['prefix'], suffix=params_path['suffix'], 
                                                          header=header, alm_data=ialm_data, clear=False, verbose=params_general['verbose'])        
                    if params_general['verbose']:
                        print('{}. saving at: {}'.format(_sim_, pathname) ) 
                del alm_matrix_isim_real, alm_matrix_isim_imag, pathname        
            ########    
            else:
                pass

# RECORDING how this simulation set was made 
for _seed_name_ in ['seed_kunc', 'seed_hi']:
    np.savetxt(os.path.join(params_general['project_dirpath'], _seed_name_), 
               np.array([params_sims[_seed_name_]]))

cov_info['status'] = 'complete'
with open(params_general['info_path'], 'w') as f:
    json.dump(hdata._to_json(cov_info), f, indent=2)
    
if params_general['verbose']:
    print('covariance_info. saving at: {}'.format(params_general['info_path']))

print('\n------------------------------------------')
print('END')
print('------------------------------------------\n')
