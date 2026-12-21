#sys.path.insert(1, os.getcwd())
import os, sys, time
from copy import deepcopy     as dcopy
import cross_functions_theory as cxft
import handling_data   as hdata
import noise_functions as fnoise
import numpy  as np
import healpy as hp
import pandas as pd
import json
import argparse
import warnings
warnings.filterwarnings("ignore")
timei       = time.time()
#####################################################################################################
# Check the python version and import configparser
#####################################################################################################
if sys.version_info[0]==2:
	import ConfigParser
	config = ConfigParser.RawConfigParser()
elif sys.version_info[0]==3:
	import configparser
	config = configparser.ConfigParser()

###################################################################
# This part is for extracting information from parameters.ini file
###################################################################
timei       = time.time()
PATH        = os.path.dirname(os.path.abspath(__file__)) #Assuming it is in the same directory that this py
INI         = "generating_APS_TransferFunction.ini"
name_params = os.path.join(PATH,INI)
if not os.path.exists(name_params):
        print(f"Error: Configuration file not found at {name_params}")
        sys.exit(1)
#
config.read(name_params)
#General
verbose          = config.getboolean("General","verbose")
project          = config.get(       "General","project")
threshold        = config.get(       "General","threshold")
#Simulations
nrealizations   = config.getint(    "Simulations","nrealizations")
nside           = config.getint(    "Simulations","nside")
include_hi      = config.getboolean("Simulations","include_hi"   )
include_fg      = config.getboolean("Simulations","include_fg"   )
apply_mask      = config.getboolean("Simulations","apply_mask"   )
include_wn      = config.getboolean("Simulations","include_wn"   )
include_beam    = config.getboolean("Simulations","include_beam" )
wn_sigma_pix    = config.getfloat(  "Simulations","wn_sigma_pix" )
beam_fwhm       = config.getfloat(  "Simulations","beam_fwhm"    )
#
numin           = config.getfloat(  "Simulations","numin"  )
numax           = config.getfloat(  "Simulations","numax"  )
nchannels       = config.getint(    "Simulations","nchannels" )
stokes          = config.get(       "Simulations","stokes" )
unit            = config.get(       "Simulations","unit"   )
funit           = config.get(       "Simulations","funit"  )

#TF
tf_hixhi      = config.getboolean("TransferFunction","tf_hixhi"     )
tf_gxhi       = config.getboolean("TransferFunction","tf_gxhi"      )
auto_hi_bins  = config.get(       "TransferFunction","auto_hi_bins" )
auto_hi_bins  = np.array([float(item.strip()) for item in auto_hi_bins.split(',')])
cross_hi_bins = config.get(       "TransferFunction","cross_hi_bins")
cross_hi_bins = np.array([float(item.strip()) for item in cross_hi_bins.split(',')])
bins          = config.get(       "TransferFunction","bins"         )

estimator     = config.get(       "TransferFunction","estimator"    )
save_simulated   = config.getboolean("TransferFunction","save_simulated"   )
save_theoretical = config.getboolean("TransferFunction","save_theoretical" )
save_hdf5        = config.getboolean("TransferFunction","save_hdf5"        )
save_txt         = config.getboolean("TransferFunction","save_txt"         )


#Algorithms
method     = config.get(   "Algorithm","method")
wtransform = config.get(   "Algorithm","wtransform")
ns         = config.getint("Algorithm","ns")

#Inputs
dirpath_chisel       = config.get("Inputs","dirpath_chisel")
dirpath_sims         = config.get("Inputs","dirpath_sims" )
prefix_sims          = config.get("Inputs","prefix_sims"  )
suffix_sims          = config.get("Inputs","suffix_sims"  )
dirpath_foregrounds  = config.get("Inputs","dirpath_foregrounds" )
dirpath_mask         = config.get("Inputs","dirpath_mask" )
filename_foregrounds = config.get("Inputs","filename_foregrounds" )
filename_mask        = config.get("Inputs","filename_mask" )
#
filepath_field1      = config.get("Inputs","filepath_field1")
filepath_cross       = config.get("Inputs","filepath_cross" )
#
#Outputs
pathout              = config.get(    "Outputs","pathout"         )
###############################################################################
# You can modify any options in the parameters.ini file by the command terminal
###############################################################################
parser = argparse.ArgumentParser(description='Modify by the command terminal parameters in {} file'.format(INI))
#General
parser.add_argument('--verbose'         , type=hdata.str2bool, dest = 'verbose'  , default = verbose   , help = 'Enable verbose output (True/False).')
parser.add_argument('--project'         , action = 'store'   , dest = 'project'  , default = project   , help = 'Project name to be used as directory name.')
parser.add_argument('--threshold'       , action = 'store'   , dest = 'threshold', default = threshold , help = 'Threshold value for Cls.')

#Simulations
parser.add_argument('--nrealizations'   , action = 'store'    , dest = 'nrealizations', default = nrealizations,  help = 'Number of realizations to estimate the transfer function.')
parser.add_argument('--nside'           , action = 'store'    , dest = 'nside'        , default = nside        , help = 'Nside for healpy/Healpix maps.')
parser.add_argument('--include_hi'      , action = 'store'   , dest = 'include_hi'      , default = include_hi    , help = 'Including or not the HI maps in the analysis', type=hdata.str2bool )
parser.add_argument('--include_fg'      , action = 'store'   , dest = 'include_fg'      , default = include_fg    , help = 'Including or not the Foregrounds (FG) maps in the analysis', type=hdata.str2bool )
parser.add_argument('--apply_mask'      , type=hdata.str2bool , dest = 'apply_mask'   , default = apply_mask   , help = 'Apply mask (True/False).')
parser.add_argument('--include_wn'      , type=hdata.str2bool , dest = 'include_wn'   , default = include_wn   , help = 'Include white noise (True/False).')
parser.add_argument('--include_beam'    , type=hdata.str2bool , dest = 'include_beam' , default = include_beam , help = 'Include beam effect (True/False).')
parser.add_argument('--wn_sigma_pix'    , action = 'store'    , dest = 'wn_sigma_pix' , default = wn_sigma_pix , help = 'White noise sigma per pixel.')
parser.add_argument('--beam_fwhm'       , action = 'store'    , dest = 'beam_fwhm'    , default = beam_fwhm    , help = 'Beam FWHM in arcmin.')
parser.add_argument('--numin'           , action = 'store'    , dest = 'numin'        , default = numin        , help = 'Minimum frequency.')
parser.add_argument('--numax'           , action = 'store'    , dest = 'numax'        , default = numax        , help = 'Maximum frequency.')
parser.add_argument('--nchannels'       , action = 'store'    , dest = 'nchannels'    , default = nchannels    , help = 'Number of frequency bands.')
parser.add_argument('--unit'            , action = 'store'    , dest = 'unit'         , default = unit         , help = 'Map units.')
parser.add_argument('--funit'           , action = 'store'    , dest = 'funit'        , default = funit        , help = 'Frequency units.')
parser.add_argument('--stokes'          , action = 'store'    , dest = 'stokes'       , default = stokes       , help = 'Stokes parameter.')

#TransferFunction
parser.add_argument('--tf_hixhi'        , type=hdata.str2bool, dest = 'tf_hixhi'        , default = tf_hixhi      , help = 'Calculate HIxHI transfer function (True/False).')
parser.add_argument('--tf_gxhi'         , type=hdata.str2bool, dest = 'tf_gxhi'         , default = tf_gxhi       , help = 'Calculate GxHI transfer function (True/False).' )
parser.add_argument('--auto_hi_bins'    , action = 'store'   , dest = 'auto_hi_bins'    , default = auto_hi_bins  , help = 'HI bins for auto-correlation.')
parser.add_argument('--cross_hi_bins'   , action = 'store'   , dest = 'cross_hi_bins'   , default = cross_hi_bins , help = 'HI bins for cross-correlation.')
parser.add_argument('--bins'            , action = 'store'   , dest = 'bins'            , default = bins          , help = 'Galaxy bins: all, 0to8, 3, 1,4,7')
parser.add_argument('--estimator'       , action = 'store'   , dest = 'estimator'       , default = estimator     , help = 'Calculate variance of transfer functions (True/False).')
#parser.add_argument('--tf_variance'     , type=hdata.str2bool, dest = 'tf_variance'     , default=tf_variance        , help = 'Calculate variance of transfer functions (True/False).')
parser.add_argument('--save_simulated'  , type=hdata.str2bool, dest = 'save_simulated'  , default=save_simulated  , help = 'Save simulated data (True/False).')
parser.add_argument('--save_theoretical', type=hdata.str2bool, dest = 'save_theoretical', default=save_theoretical, help = 'Save theoretical data (True/False).')
parser.add_argument('--save_hdf5'       , type=hdata.str2bool, dest = 'save_hdf5'       , default=save_hdf5       , help = 'Save output as HDF5 (True/False).')
parser.add_argument('--save_txt'        , type=hdata.str2bool, dest = 'save_txt'        , default=save_txt        , help = 'Save output as TXT (True/False).')

#Algorithms
parser.add_argument('--method'    , action = 'store', dest = 'method'    , default = method    , help = 'Blind Foreground Removal Algorithm.')
parser.add_argument('--wtransform', action = 'store', dest = 'wtransform', default = wtransform, help = 'Wavelet transform type.')
parser.add_argument('--ns'        , action = 'store', dest = 'ns'        , default = ns        , help = 'Number of independent templates.')

#IN/OUTPUT
parser.add_argument('--dirpath_chisel'      , action = 'store', dest = 'dirpath_chisel'      , default = dirpath_chisel      , help = '')
parser.add_argument('--dirpath_sims'        , action = 'store', dest = 'dirpath_sims'        , default = dirpath_sims        , help = '')
parser.add_argument('--prefix_sims'         , action = 'store', dest = 'prefix_sims'         , default = prefix_sims         , help='')
parser.add_argument('--suffix_sims'         , action = 'store', dest = 'suffix_sims'         , default = suffix_sims         , help='')
parser.add_argument('--dirpath_foregrounds' , action = 'store', dest = 'dirpath_foregrounds' , default = dirpath_foregrounds , help = '')
parser.add_argument('--dirpath_mask'        , action = 'store', dest = 'dirpath_mask'        , default = dirpath_mask        , help = '')
parser.add_argument('--filename_foregrounds', action = 'store', dest = 'filename_foregrounds', default = filename_foregrounds, help = '')
parser.add_argument('--filename_mask'       , action = 'store', dest = 'filename_mask'       , default = filename_mask       , help = '')
parser.add_argument('--filepath_field1'     , action = 'store', dest = 'filepath_field1'     , default = filepath_field1     , help = '')
parser.add_argument('--filepath_cross'      , action = 'store', dest = 'filepath_cross'      , default = filepath_cross      , help = '')
parser.add_argument('--pathout'             , action = 'store', dest = 'pathout'             , default = pathout             , help = '')

arguments = parser.parse_args()
###############################################################################
# Variables
###############################################################################
#General
verbose   = bool(arguments.verbose   )
project   = str( arguments.project   )
threshold = float(arguments.threshold)

#Simulations
nrealizations   = int( arguments.nrealizations )
nside           = int( arguments.nside         )
include_hi      = bool(arguments.include_hi    )
include_fg      = bool(arguments.include_fg    )
apply_mask      = bool(arguments.apply_mask    )
include_wn      = bool(arguments.include_wn    )
include_beam    = bool(arguments.include_beam  )
wn_sigma_pix    = float(arguments.wn_sigma_pix )
beam_fwhm       = float(arguments.beam_fwhm    )
#
numin            = float(arguments.numin)
numax            = float(arguments.numax)
nchannels        = int(arguments.nchannels )
stokes           = str(arguments.stokes )
unit             = str(arguments.unit   )
funit            = str(arguments.funit  )

#TF
tf_hixhi         = bool(arguments.tf_hixhi)
tf_gxhi          = bool(arguments.tf_gxhi )
#bins             = str( arguments.bins)
auto_hi_bins     = np.asarray(arguments.auto_hi_bins , dtype=np.int32)
cross_hi_bins    = np.asarray(arguments.cross_hi_bins, dtype=np.int32)
bins             = str(arguments.bins        )
estimator        = str(arguments.estimator   )
save_simulated   = bool(arguments.save_simulated   ) 
save_theoretical = bool(arguments.save_theoretical )
save_hdf5        = bool(arguments.save_hdf5 )
save_txt         = bool(arguments.save_txt  )

#Algorithms
method     = str(arguments.method    )
wtransform = str(arguments.wtransform)
ns         = int( arguments.ns       )

#IN/OUTPUT
dirpath_chisel       = str(arguments.dirpath_chisel)
dirpath_sims         = str(arguments.dirpath_sims)
prefix_sims          = str(arguments.prefix_sims) or None
suffix_sims          = str(arguments.suffix_sims) or None
dirpath_foregrounds  = str(arguments.dirpath_foregrounds)
dirpath_mask         = str(arguments.dirpath_mask)
filename_foregrounds = str(arguments.filename_foregrounds)
filename_mask        = str(arguments.filename_mask)
filepath_field1      = str(arguments.filepath_field1)
filepath_cross       = str(arguments.filepath_cross)
pathout              = str(arguments.pathout )

dirpath_savedata = os.path.join(pathout, project)
#####################################################################################################################################################################
if filename_mask=="":
    filename_mask=None
lell  = np.arange(int(3*nside))
fell  = lell*(lell+1)/2/np.pi           
if 0:#apply_namaster:   #<-- not implemented yet
    import pymaster as nmt
    b_nmt = nmt.NmtBin.from_nside_linear(nside, nlb=namaster_delell)     
    leff  = b_nmt.get_effective_ells()
    feff  = leff*(leff+1)/2/np.pi    
else:   #<-- not implemented yet
    b_nmt = None
    leff  = dcopy(lell)
    feff  = dcopy(fell)

if not include_hi and not include_fg:
    raise ValueError('include_hi and include_fg cannot be mutually False. '
                     'At least one must be True in order to have a Foreground Removal approach')        
#####################################################################################################################################################################
params_general = pd.Series({'verbose'  : verbose,
                            'project'  : project,
                            'threshold': threshold,
                           })

params_sims = pd.Series({'nreals'         : nrealizations,
                         'nside'          : nside,                                          

                         'include_hi'     : include_hi,
                         'include_fg'     : include_fg,                            
                         'apply_mask'     : apply_mask,
                         'include_wn'     : include_wn,
                         'include_beam'   : include_beam,
                         'wn_sigma_pix'   : wn_sigma_pix,
                         'beam_fwhm'      : beam_fwhm,        
                         'numin'          : numin,
                         'numax'          : numax,
                         'nchannels'      : nchannels,
                         'stokes'         : stokes,
                         'unit'           : unit,
                         'funit'          : funit,                         
                        })
               
params_tf = pd.Series({'tf_hixhi'        : tf_hixhi,
                       'tf_gxhi'         : tf_gxhi,
                       'bins_arg'        : bins ,
                       'auto_hi_bins'    : auto_hi_bins,
                       'cross_hi_bins'   : cross_hi_bins,                    
                       'estimator'       : estimator,
                       'save_simulated'  : save_simulated,
                       'save_theoretical': save_theoretical,
                       'save_hdf5'       : save_hdf5,
                       'save_txt'        : save_txt,
                      })   

params_chisel = pd.Series({'method'    :method,
                           'wtransform':wtransform,
                           'ns'        :ns})            

params_inout = pd.Series({'dirpath_chisel'      : dirpath_chisel,
                          'dirpath_sims'        : dirpath_sims,
                          'dirpath_foregrounds' : dirpath_foregrounds,
                          'dirpath_mask'        : dirpath_mask,
                          'dirpath_savedata'    : dirpath_savedata,   
                          'prefix_sims'         : prefix_sims, 
                          'suffix_sims'         : suffix_sims,                           
                          'filename_foregrounds': filename_foregrounds,                
                          'filename_mask'       : filename_mask,
                          'filepath_field1'     : filepath_field1,
                          'filepath_cross'      : filepath_cross,
                          'pathout'             : pathout,
                          'sim_kwargs': {'prefix': prefix_sims, 
                                         'suffix': suffix_sims}
                       })

try:
    if params_tf['auto_hi_bins']<0:
        params_tf['auto_hi_bins'] = np.arange(params_sims['nchannels'], dtype=np.int32)
except:
    pass
#####################################################################################################    
## minimal checks
params_sims['realizations'] = hdata.sorted_sim_names(params_inout['dirpath_sims'], params_sims['nreals'])
_sim0_   = os.path.join(params_inout['dirpath_sims'], params_sims['realizations'][0])
bins_all = hdata.sim_bins(_sim0_, **params_inout['sim_kwargs'])
if params_tf['bins_arg'].strip().lower()=='all':
    params_tf['bins'] = bins_all
elif bins_all==[None]:
    raise ValueError('single unlabelled galaxy bin; use bins = all')
else:
    params_tf['bins'] = hdata.parse_bins(params_tf['bins_arg'], max(bins_all)+1)
    hdata._bin_index(bins_all, params_tf['bins'])          # raises if a bin is missing
params_tf['multi_bin'] = len(bins_all)>1
bins_lbl = None if params_tf['bins']==[None] else params_tf['bins']
if params_tf['cross_hi_bins'].size==1 and params_tf['cross_hi_bins']<0:
    params_tf['cross_hi_bins'] = np.arange(params_sims['nchannels'])
if params_general['verbose']:
    print('Sims: {}, galaxy bins {}'.format(params_sims['realizations'], params_tf['bins']))
del _sim0_, bins_all
#####################################################################################################
del verbose, project, threshold
del nrealizations, nside,  apply_mask,  include_wn, include_beam, wn_sigma_pix, beam_fwhm
del numin, numax, nchannels, unit, funit, stokes 
del tf_hixhi, tf_gxhi, bins, auto_hi_bins, cross_hi_bins, estimator, include_hi, include_fg
del save_hdf5, save_txt, save_simulated, save_theoretical, suffix_sims, prefix_sims
del method, wtransform, ns
del dirpath_chisel, dirpath_sims, dirpath_foregrounds, dirpath_mask, filename_foregrounds, filename_mask, pathout
del filepath_field1, filepath_cross, dirpath_savedata
#####################################################################################################
if 1:
    print('\n===================================================================')
    print('===================================================================')
    print('Starting the code...')
    print('===================================================================')    
    print('===================================================================\n')
#####################################################################################################
if params_general['verbose']:
    print('\n--Variables to be used:--')
    print(params_general)    
    print(params_sims   )     
    print(params_tf     )
    print(params_chisel )
    print(params_inout  )
    print()

sys.path.insert(1, params_inout['dirpath_chisel'])    
import Extension4BINGO   as cs
import load_standard_params as loadparams
import statcosmo as statc
params_maps    = loadparams.load_params_maps()
params_CS      = loadparams.load_params_CS()
params_WT      = loadparams.load_params_WT()
####
#modifying chisel params
del params_maps['iseed']    
params_CS['method']     = dcopy(params_chisel['method'])
params_CS['wtransform'] = dcopy(params_chisel['wtransform'])
params_CS['ns']         = dcopy(params_chisel['ns'])
####
if params_general['verbose']:
    print('--CHISEL infos:--')
    print(params_maps)
    print(params_CS)
    print(params_WT)
#####################################################################################################
#loading Foregrodun (FG) maps and the mask
Mfg = hdata.getmap(dirpath_=params_inout.dirpath_foregrounds, filename_=params_inout.filename_foregrounds, healpix_readingformat=False, hdu=1)
if (params_sims.apply_mask) and (params_inout.dirpath_mask!="") and (params_inout.filename_mask!=""):
    MASK = hdata.getmap(dirpath_=params_inout.dirpath_mask, filename_=params_inout.filename_mask, healpix_readingformat=False, hdu=1)
    params_chisel['coverage_flag'] = 'masked'
    if params_inout['pathout'] =="":
        params_inout['pathout'] = 'masked'    
else:
    MASK = np.ones_like(Mfg[0,:])
    params_chisel['coverage_flag'] = 'fullsky'
    if params_inout['pathout'] =="":
        params_inout['pathout'] = 'fullsky'

#hdata.file_verification( params_inout['dirpath_savedata'], '', '')#, params_inout['pathout'] )
#params_inout['dirpath_savedata'] = os.path.join(params_inout['dirpath_savedata'], params_inout['pathout'] )
hdata.file_verification(params_inout['dirpath_savedata'],'','ns{}'.format(params_CS['ns']))
params_inout['dirpath_savedata_ns'] = os.path.join(params_inout['dirpath_savedata'],'ns{}'.format(params_CS['ns']))   
#####################################################################################################
output_info = {'field':'field', 'nside':params_sims.nside, 
               'frequency'   :{'min':params_sims.numin, 'max':params_sims.numax,'nchannels':params_sims.nchannels,  'funit':params_sims.funit}, #[425]
               'stokes'      :params_sims['stokes'],
               'coverage'    :None,#params_chisel['coverage_flag'], 
               'pathout'     :params_inout['dirpath_savedata_ns'],
               'apply_beam'  :False, 
               'namePL'      :False, 
               'nameFG'      :params_inout.filename_foregrounds, 
               'apply_mask'  :params_sims.apply_mask, 
               'nameM'       :params_inout.filename_mask,               
               'pathdir_N'   :False
              }

output_info['filename'] = hdata.new_formattingnames(F         = output_info['field'], 
                                                    S         = output_info['stokes'], 
                                                    NSIDE_    = output_info['nside'], 
                                                    freq_min  = int(output_info['frequency']['min']), 
                                                    freq_max  = int(output_info['frequency']['max']),
                                                    freq_unit = output_info['frequency']['funit'],
                                                    Num_      = output_info['frequency']['nchannels'], 
                                                    C         = output_info['coverage'], 
                                                    Bres=None,Bmodel=None,A=None, R='')
#####################################################################################################
if params_general['verbose']:
    print('\n------------------------------------------------------------------')
    print('Loading the APS theoretically simulated')
    print('------------------------------------------------------------------\n')

clf1, ell_th = hdata.load_theory_matrix(params_inout['filepath_field1']) #(nch, nch, nell)

if clf1.shape[0]!=Mfg.shape[0]:
    raise ValueError('theory has {} channels, FG cube has {}'.format(clf1.shape[0], Mfg.shape[0]))
    
if params_tf.tf_gxhi:
    clcx, ell_cx = hdata.load_theory_cross(params_inout['filepath_cross'], bins=bins_lbl) #(nbins, nch, nell)

N        = params_sims['nchannels']
npix     = hp.nside2npix(params_sims.nside)
keys     = ['alm_hi_sim'] + (['alm_kappa_sim'] if params_tf.tf_gxhi else [])
filename = '{}_{}'.format('noisy'    if params_sims['include_wn']   else 'noiseless',
                          'smoothed' if params_sims['include_beam'] else 'smoothless')
if not params_sims['include_hi']: filename += '_noHI'
if not params_sims['include_fg']: filename += '_noFG'
    
if params_general['verbose']:
    print('\n------------------------------------------------------------------')
    print('Starting the Foreground Removal Process')
    print('And the Transfer Function estimation   ')
    print('------------------------------------------------------------------\n')
# --- smoothed FG computed once ---
if params_sims['include_beam']:
    if params_general['verbose']: print("Pre-computing smoothed foregrounds...")
    Xfg_smoothed = np.vstack([hp.smoothing(m, fwhm=params_sims['beam_fwhm'], pol=False) for m in Mfg])
else:
    Xfg_smoothed = Mfg
    
params_maps["getdata"] = "observed"
alpha_ch_list, alpha_cx_list = [], []

for j, jsim in enumerate(params_sims['realizations'][1:]):#without sim0
    if params_general['verbose']: print('Job {}/{} -- Sim: {}'.format(j+1, len(params_sims['realizations']), jsim))
    _d_ = hdata.load_jsim(jsim, keys, params_tf, params_inout)
    alm_hi_jsim = _d_['alm_hi_sim']               # (nch, nalm)
    alm_k_sim   = _d_.get('alm_kappa_sim')        # (nbins, nalm) or None
    del _d_
    if alm_hi_jsim.shape[0]!=N:
        raise ValueError('{}: {} HI channels, nchannels={}'.format(jsim, alm_hi_jsim.shape[0], N))
    Mhi = np.asarray(hp.alm2map(list(alm_hi_jsim), params_sims.nside, pol=False))   # (M, npix)
    # beam
    if params_sims['include_beam']:
        Xhi = np.vstack([hp.smoothing(m, fwhm=params_sims['beam_fwhm'], pol=False) for m in Mhi])
    else:
        Xhi = Mhi
    Xfg  = Xfg_smoothed
    Xsky = params_sims['include_fg']*Xfg + params_sims['include_hi']*Xhi 
    # WN: white noise
    WN = (np.random.normal(loc=0, scale=params_sims['wn_sigma_pix'], size=(N, npix))
          if params_sims['include_wn'] else np.zeros_like(Mhi))
    # FG removal
    params_cs, params_wt = cs.load(params_CS, params_WT)
    X  = (Xsky+WN)*MASK
    X  = cs.adaptation_maps(X, params_maps, params_inout)
    Xr = cs.maps2CSmaps(X, params_wt, params_cs)
    Ae      = Xr['mixmatrix']
    Ae_inv  = np.dot(np.linalg.inv(np.dot(Ae.T,Ae)),Ae.T)
    Wfg     = np.dot(Ae, Ae_inv)
    # alms
    alm_wn_sim = 0 if not params_sims['include_wn'] else np.array([hp.map2alm(m, pol=False) for m in WN*MASK])
    alm_hi_sim = np.vstack([hp.map2alm(m, pol=False) for m in Xhi])
    alm_hi_est = np.vstack([hp.map2alm(m, pol=False) for m in Xr['reconstruction']['21cm']])
    # spectra and TF
    if params_tf.tf_hixhi:
        ch_sim = np.vstack([hp.alm2cl(a) for a in alm_hi_sim+alm_wn_sim])
        ch_est = np.vstack([hp.alm2cl(a) for a in alm_hi_est])
        if params_general['threshold']>0:
            ch_sim[np.abs(ch_sim)<params_general['threshold']] = 0
        alpha_ch_list.append((ch_sim/ch_est).ravel())
        ndim_ch = ch_sim.shape  # (nch, nell)
    if params_tf.tf_gxhi:
        cx_sim = np.stack([np.vstack([hp.alm2cl(alms1=ak, alms2=a) for a in alm_hi_sim+alm_wn_sim]) for ak in alm_k_sim])
        cx_est = np.stack([np.vstack([hp.alm2cl(alms1=ak, alms2=a) for a in alm_hi_est])           for ak in alm_k_sim])
        if params_general['threshold']>0:
            cx_sim[np.abs(cx_sim)<params_general['threshold']] = 0
        alpha_cx_list.append((cx_sim/cx_est).ravel())
        ndim_cx = cx_sim.shape # (nbins, nch, nell)
    del Mhi, X, Xr, WN

# Post-Loop Reassembly
if params_tf.tf_hixhi:
    alpha_ch_flat = np.vstack(alpha_ch_list)                         # (nsims, nch*nell)
    var_alpha_ch  = np.var(alpha_ch_flat, axis=0).reshape(ndim_ch)
if params_tf.tf_gxhi:
    alpha_cx_flat = np.vstack(alpha_cx_list)                         # (nsims, nbins*nch*nell)
    var_alpha_cx  = np.var(alpha_cx_flat, axis=0).reshape(ndim_cx)
nsims = len(alpha_ch_list or alpha_cx_list)       
#####################################################################################################     
if params_general['verbose']: 
    print('\n------------------------------------------------------------------')
    print('Saving')
    print('------------------------------------------------------------------\n')
#####################
# HELPER
def save_tf(prefix, alpha, extra, header=''):
    import h5py
    base = os.path.join(params_inout['dirpath_savedata_ns'], '{}_{}'.format(prefix, filename))
    if params_tf.save_hdf5:
        with h5py.File(base+'.h5', 'w') as f:
            f['alpha'] = alpha
            for k, v in extra.items(): f[k] = v
            f.attrs.update({'estimator': params_tf['estimator'], 'nsims': nsims,
                            'filepath_field1': params_inout['filepath_field1']})
        if params_general['verbose']: print('saving at... {}.h5'.format(base))
    if params_tf.save_txt:
        np.savetxt(base+'.txt', alpha.T, fmt='%e', header=header)
        if params_general['verbose']: print('saving at... {}.txt'.format(base))
#####################
# beam (and noise) for the theory
blf1 = 1 if not params_sims['include_beam'] else fnoise.bl_function(params_sims['beam_fwhm'], 
                                                                    lmax=ell_th[-1])
common = {'mixmatrix': Ae, 'Wfg': Wfg}  #from the last realization
### AUTO
if params_tf.tf_hixhi:
    hi_bins = params_tf['auto_hi_bins']
    if params_tf.save_theoretical:
        C_th = clf1*blf1**2 #(nch, nch, nell)
        if params_sims['include_wn']:
            fsky  = MASK[MASK>0].size/MASK.size
            Nl_th = fsky*(params_sims['wn_sigma_pix']**2)*hp.nside2pixarea(params_sims['nside'])
            C_th  = C_th + Nl_th*np.eye(N)[:, :, None]
        R            = np.eye(N) - Wfg
        C_out        = np.einsum('ij,jkl,ik->il', R, C_th, R) #[R C R^T]_ii
        alpha_ch_thr = (np.einsum('iil->il', C_th)/C_out)[hi_bins, :]
        save_tf('alpha_ch_thr', 
                alpha_ch_thr, 
                dict(common, hi_bins=hi_bins),
                header='hi_bins: {}'.format(hi_bins))
    if params_tf.save_simulated:
        est, _       = statc.get_estimator(alpha_ch_flat, params_tf['estimator'], axis=0)
        alpha_ch_sim = est.reshape(ndim_ch)[hi_bins, :]
        save_tf('alpha_ch_sim', 
                alpha_ch_sim,
                dict(common, hi_bins=hi_bins, alpha_matrix=alpha_ch_flat, variance_alpha=var_alpha_ch),
                header='hi_bins: {}'.format(hi_bins))

### CROSS (one file per galaxy bin)
if params_tf.tf_gxhi:
    hi_bins = params_tf['cross_hi_bins']
    if params_tf.save_theoretical:
        C_cx = clcx*blf1 # (nbins, nch, nell)
        with np.errstate(divide='ignore', invalid='ignore'):
            alpha_cx_thr = 1/( 1-np.einsum('ij,bjl->bil',Wfg,C_cx)/C_cx )
    if params_tf.save_simulated:
        est, _ = statc.get_estimator(alpha_cx_flat, params_tf['estimator'], axis=0)
        est    = est.reshape(ndim_cx)  # (nbins, nch, nell)
        mat    = alpha_cx_flat.reshape(nsims, *ndim_cx)
    for ib, gb in enumerate(params_tf['bins']):
        tag   = hdata.bin_tag(gb, params_tf)
        extra = dict(common, hi_bins=hi_bins, g_bin=-1 if gb is None else gb)
        hdr   = 'g_bin: {} | hi_bins: {}'.format(gb, hi_bins)
        if params_tf.save_theoretical:
            save_tf('alpha_cx_thr'+tag, alpha_cx_thr[ib][hi_bins, :], extra, hdr)
        if params_tf.save_simulated:
            save_tf('alpha_cx_sim'+tag, est[ib][hi_bins, :],
                    dict(extra, alpha_matrix=mat[:, ib].reshape(nsims, -1),
                         variance_alpha=var_alpha_cx[ib]), hdr)    
#####################################################################################################     
if 1:
    timef = dcopy( time.time() - timei )
    print('\n------------------------------------------')
    print('END | running time: {} min'.format( np.around(timef/60,decimals=2)))
    print('------------------------------------------\n')