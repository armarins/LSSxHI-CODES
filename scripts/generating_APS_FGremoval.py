#sys.path.insert(1, os.getcwd())
import os, sys, time
import argparse, warnings
import cross_functions_theory as cxft
import handling_data as hdata
import numpy as np
import healpy as hp
import pandas as pd
from copy import deepcopy as dcopy
warnings.filterwarnings("ignore")
#####################################################################################################
if 1:
    print('\n===================================================================')
    print('===================================================================')
    print('Starting the code...')
    print('===================================================================')    
    print('===================================================================\n')
#####################################################################################################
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

PATH = os.path.dirname(os.path.abspath(__file__))#PATH='/data/AMARINS/LSSxHI-CODES/scripts'
###################################################################
# This part is for extracting information from parameters.ini file
###################################################################
timei       = time.time()
INI         = "generating_APS_FGremoval.ini"
name_params = os.path.join(PATH,INI)
config.read(name_params)
#General
verbose          = config.getboolean("General","verbose")
project          = config.get(       "General","project")
#load_simulations = config.getboolean("General","load_simulations")
#Simulations
nrealizations   = config.getint(    "Simulations","nrealizations")
lmax            = config.getint(    "Simulations","lmax")
apply_mask      = config.getboolean("Simulations","apply_mask" )

#Algorithms
method     = config.get(   "Algorithm","method")
wtransform = config.get(   "Algorithm","wtransform")
ns         = config.getint("Algorithm","ns")

#PATH
dirpath_chisel       = config.get("PATH","dirpath_chisel")
dirpath_sims         = config.get("PATH","dirpath_sims" )
dirpath_foregrounds  = config.get("PATH","dirpath_foregrounds" )
dirpath_mask         = config.get("PATH","dirpath_mask" )
filename_foregrounds = config.get("PATH","filename_foregrounds" )
filename_mask        = config.get("PATH","filename_mask" )
prefix_sims          = config.get("PATH","prefix_sims" )
suffix_sims          = config.get("PATH","suffix_sims" )

#
filepath_field1       = config.get("PATH","filepath_field1")
filepath_field2       = config.get("PATH","filepath_field2")
filepath_cross        = config.get("PATH","filepath_cross" )

#FITS SAVING
dirpath_savedata = config.get("FITS","dirpath_savedata" )
filename_newdir  = config.get("FITS","filename_newdir"  )
save_format      = config.get("FITS","save_format"      )
map_dtype        = config.get("FITS","map_dtype"        )

#FITS
nside  = config.getint("FITS","nside")
numin  = config.getfloat("FITS","numin")
numax  = config.getfloat("FITS","numax")
nbands = config.getint("FITS","nbands")
funit  = config.get(   "FITS","funit")
unit   = config.get(   "FITS","unit")
stokes = config.get(   "FITS","stokes")


###############################################################################
# You can modify any options in the parameters.ini file by the command terminal
###############################################################################
parser = argparse.ArgumentParser(description='Modify by the command terminal parameters in {} file'.format(INI))
#General
parser.add_argument('--verbose'         , action = 'store', dest = 'verbose'          , default = verbose          , help = '',type=hdata.str2bool)
parser.add_argument('--project'         , action = 'store', dest = 'project'          , default = project          , help = '')
#parser.add_argument('--load_simulations', action = 'store', dest = 'load_simulations' , default = load_simulations , help = '')

#Simulations
parser.add_argument('--nrealizations', action = 'store', dest = 'nrealizations', default = nrealizations, help = '')
parser.add_argument('--lmax'         , action = 'store', dest = 'lmax'         , default = lmax         , help = '')
parser.add_argument('--apply_mask'   , action = 'store', dest = 'apply_mask'   , default = apply_mask   , help = '',type=hdata.str2bool)

#Algorithms
parser.add_argument('--method'    , action = 'store', dest = 'method'    , default = method    , help = '')
parser.add_argument('--wtransform', action = 'store', dest = 'wtransform', default = wtransform, help = '')
parser.add_argument('--ns'        , action = 'store', dest = 'ns'        , default = ns        , help = '')

#PATH
parser.add_argument('--dirpath_chisel'      , action = 'store', dest = 'dirpath_chisel'      , default = dirpath_chisel      , help = '')
parser.add_argument('--dirpath_sims'        , action = 'store', dest = 'dirpath_sims'        , default = dirpath_sims        , help = '')
parser.add_argument('--dirpath_foregrounds' , action = 'store', dest = 'dirpath_foregrounds' , default = dirpath_foregrounds , help = '')
parser.add_argument('--dirpath_mask'        , action = 'store', dest = 'dirpath_mask'        , default = dirpath_mask        , help = '')
parser.add_argument('--filename_foregrounds', action = 'store', dest = 'filename_foregrounds', default = filename_foregrounds, help = '')
parser.add_argument('--filename_mask'       , action = 'store', dest = 'filename_mask'       , default = filename_mask       , help = '')

parser.add_argument('--filepath_field1'     , action = 'store', dest = 'filepath_field1'     , default = filepath_field1     , help = '')
parser.add_argument('--filepath_field2'     , action = 'store', dest = 'filepath_field2'     , default = filepath_field2     , help = '')
parser.add_argument('--filepath_cross'      , action = 'store', dest = 'filepath_cross'      , default = filepath_cross      , help = '')

parser.add_argument('--prefix_sims'      , action = 'store', dest = 'prefix_sims'      , default = prefix_sims      , help = '')
parser.add_argument('--suffix_sims'      , action = 'store', dest = 'suffix_sims'      , default = suffix_sims      , help = '')

#FITS
parser.add_argument('--dirpath_savedata', action = 'store', dest = 'dirpath_savedata', default = dirpath_savedata, help = '')
parser.add_argument('--filename_newdir' , action = 'store', dest = 'filename_newdir' , default = filename_newdir , help = '')
parser.add_argument('--save_format'     , action = 'store', dest = 'save_format'     , default = save_format , help = '')
parser.add_argument('--map_dtype'       , action = 'store', dest = 'map_dtype'       , default = map_dtype   , help = '')
 
parser.add_argument('--nside'     , action = 'store', dest = 'nside'     , default = nside     , help = '')
parser.add_argument('--numin'     , action = 'store', dest = 'numin'     , default = numin     , help = '')
parser.add_argument('--numax'     , action = 'store', dest = 'numax'     , default = numax     , help = '')
parser.add_argument('--nbands'    , action = 'store', dest = 'nbands'    , default = nbands    , help = '')
parser.add_argument('--unit'      , action = 'store', dest = 'unit'      , default = unit      , help = '')
parser.add_argument('--stokes'    , action = 'store', dest = 'stokes'    , default = stokes    , help = '')
parser.add_argument('--funit'     , action = 'store', dest = 'funit'     , default = funit     , help = '')

arguments = parser.parse_args()
###############################################################################
# Variables
###############################################################################
#General
verbose          = bool(arguments.verbose)
project          = str( arguments.project)
#load_simulations = bool(arguments.load_simulations)
#Simulations
nrealizations  = int( arguments.nrealizations)
lmax           = int( arguments.lmax)
apply_mask     = bool(arguments.apply_mask)
#Algorithms
method     = str(arguments.method)
wtransform = str(arguments.wtransform)
ns         = int( arguments.ns)
#PATH
dirpath_chisel       = str(arguments.dirpath_chisel)
dirpath_sims         = str(arguments.dirpath_sims)
dirpath_foregrounds  = str(arguments.dirpath_foregrounds)
dirpath_mask         = str(arguments.dirpath_mask)
filename_foregrounds = str(arguments.filename_foregrounds)
filename_mask        = str(arguments.filename_mask)

filepath_field1      = str(arguments.filepath_field1)
filepath_field2      = str(arguments.filepath_field2)
filepath_cross       = str(arguments.filepath_cross)
prefix_sims          = str(arguments.prefix_sims)
suffix_sims          = str(arguments.suffix_sims)

#FITS
dirpath_savedata = str(arguments.dirpath_savedata)
filename_newdir  = str(arguments.filename_newdir)
save_format      = str(arguments.save_format)
map_dtype        = str(arguments.map_dtype)

nside      = int(arguments.nside)
numin      = float(arguments.numin)
numax      = float(arguments.numax)
nbands     = int(arguments.nbands)
unit       = str(arguments.unit)
stokes     = str(arguments.stokes)
funit      = str(arguments.funit)


dirpath_savedata = os.path.join(dirpath_savedata, project)
######################################################################################################################
######################################################################################################################
params_general = pd.Series({'verbose':verbose,
                            'project':project
                           })
                            #'load_simulations':load_simulations})

params_sims = pd.Series({'nreals'    :nrealizations,
                         'lmax'      :lmax,
                         'apply_mask':apply_mask
                       })
               
params_chisel = pd.Series({'method'    :method,
                           'wtransform':wtransform,
                           'ns'        :ns
                         })            

params_path = pd.Series({'dirpath_chisel'      : dirpath_chisel,
                         'dirpath_sims'        : dirpath_sims,
                         'dirpath_foregrounds' : dirpath_foregrounds,
                         'dirpath_mask'        : dirpath_mask,
                         'dirpath_savedata'    : dirpath_savedata,                         
                         'filename_foregrounds': filename_foregrounds,                
                         'filename_mask'       : filename_mask,
                         'filename_newdir'     : filename_newdir,
                         'filepath_field1'     : filepath_field1,
                         'filepath_field2'     : filepath_field2,
                         'filepath_cross'      : filepath_cross,                               
                        })

params_fits = pd.Series({'nside'      : nside,
                         'numin'      : numin,
                         'numax'      : numax,
                         'nbands'     : nbands,
                         'unit'       : unit,
                         'stokes'     : stokes,
                         'funit'      : funit,
                         'save_format': save_format.strip().lower(),
                         'map_dtype'  : map_dtype.strip().lower()
                       })

if params_fits['save_format'] not in ('fits', 'h5'):
    raise ValueError("save_format must be 'fits' or 'h5'")
if params_fits['map_dtype'] not in ('float64', 'float32'):
    raise ValueError("map_dtype must be 'float64' or 'float32'")

params_path['sim_kwargs'] = {'prefix': prefix_sims or None,
                             'suffix': suffix_sims or None}

#del verbose, project#, load_simulations
del nrealizations, lmax, apply_mask
del method, wtransform, ns
del dirpath_chisel, dirpath_sims, dirpath_foregrounds, dirpath_mask, filename_foregrounds, filename_mask, dirpath_savedata,filename_newdir,filepath_field1,filepath_field2,filepath_cross,prefix_sims,suffix_sims
del nside, numin, numax, nbands, unit, stokes, map_dtype, save_format,funit

######################################################################################################################
######################################################################################################################
if params_general['verbose']:
    print('\n--Variables to be used:--')
    print(params_general)    
    print(params_sims)    
    print(params_path)
    print(params_fits)
    print()

sys.path.insert(1, params_path['dirpath_chisel'])    
import Extension4BINGO   as cs
import load_standard_params as loadparams
#import pyMRS as pymrs
#import statcosmo as statc
params_maps    = loadparams.load_params_maps()
params_CS      = loadparams.load_params_CS()
params_WT      = loadparams.load_params_WT()
params_path_cs = loadparams.load_params_path('amarins')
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

######################################################################################################################
######################################################################################################################
#loading Foregrodun (FG) maps and the mask
Mfg = hdata.getmap(dirpath_=params_path.dirpath_foregrounds, filename_=params_path.filename_foregrounds, healpix_readingformat=False, hdu=1)
if (params_sims.apply_mask) and (params_path.dirpath_mask!="") and (params_path.filename_mask!=""):
    MASK = hdata.getmap(dirpath_=params_path.dirpath_mask, filename_=params_path.filename_mask, healpix_readingformat=False, hdu=1)
    params_chisel['coverage_flag'] = 'masked'
    if params_path['filename_newdir'] =="":
        params_path['filename_newdir'] = 'masked'    
else:
    MASK = np.ones_like(Mfg[0,:])
    params_chisel['coverage_flag'] = 'fullsky'
    if params_path['filename_newdir'] =="":
        params_path['filename_newdir'] = 'fullsky'


hdata.file_verification( params_path['dirpath_savedata'], '', params_path['filename_newdir'] )
params_path['dirpath_savedata'] = os.path.join(params_path['dirpath_savedata'], params_path['filename_newdir'] )


hdata.file_verification(params_path['dirpath_savedata'],'','ns{}'.format(params_CS['ns']))
params_path['dirpath_savedata_ns'] = os.path.join(params_path['dirpath_savedata'],'ns{}'.format(params_CS['ns']))
######################################################################################################################
######################################################################################################################
output_info = {'field':'field', 'nside':params_fits.nside, 
               'frequency'   :{'min'   :params_fits.numin, 
                               'max'   :params_fits.numax,
                               'nbands':params_fits.nbands,  
                               'funit'  :params_fits.funit
                              }, 
               'stokes'      :params_fits['stokes'],
               'coverage'    :params_chisel['coverage_flag'], 
               'pathout'     :params_path['dirpath_savedata_ns'],
               'apply_beam'  :False, 
               'namePL'      :False, 
               'nameFG'      :params_path.filename_foregrounds, 
               'apply_mask'  :params_sims.apply_mask, 
               'nameM'       :params_path.filename_mask,               
               'pathdir_N'   :False
              }

output_info['filename'] = hdata.new_formattingnames(F=output_info['field'], 
                                                    S=output_info['stokes'], 
                                                    NSIDE_=output_info['nside'], 
                                                    freq_min=int(output_info['frequency']['min']), 
                                                    freq_max=int(output_info['frequency']['max']),
                                                    freq_unit=output_info['frequency']['funit'],
                                                    Num_=output_info['frequency']['nbands'], 
                                                    C=output_info['coverage'], 
                                                    Bres=None,Bmodel=None,A=None, R='')
######################################################################################################################
######################################################################################################################
if 1:
    print('\n------------------------------------------------------------------')
    print('Loading the APS theoretically simulated')
    print('------------------------------------------------------------------\n')

clf1, ellf1 = hdata.load_theory_auto(params_path['filepath_field1'])   # txt or HIxHI .h5
if clf1.shape[0]!=Mfg.shape[0]:
    raise ValueError('theory has {} HI channels but the FG cube has {}'.format(clf1.shape[0], Mfg.shape[0]))
del clf1, ellf1

params_sims['realizations'] = hdata.sorted_sim_names(params_path['dirpath_sims'], params_sims.nreals)
_sim0_   = os.path.join(params_path['dirpath_sims'], params_sims['realizations'][0])
sims_fmt = hdata.sim_format(_sim0_, **params_path['sim_kwargs'])
if params_general['verbose']:
    print('Simulations: {} format, using {}'.format(sims_fmt, params_sims['realizations']))
del _sim0_    

######################################################################################################################
######################################################################################################################

def _remove_stale(d, fmt):#HELPER
    '''
    It removes the other format's files, 
    so a rerun in a different format doesn't leave both in the same sim<j> folder
    '''
    for n in os.listdir(d):
        if fmt=='fits' and n.endswith('.fits') and any(k in n for k in hdata.REC_KEYS):
            os.remove(os.path.join(d, n))
        if fmt=='h5' and n==hdata.REC_H5:
            os.remove(os.path.join(d, n))
            
if 1:
    print('\n------------------------------------------------------------------')
    print('Starting the Foreground Removal Process')
    print('------------------------------------------------------------------\n')
rec_attrs = {'method'     : str(params_chisel['method']),
             'wtransform' : str(params_chisel['wtransform']),
             'ns'         : int(params_chisel['ns']),
             'coverage'   : str(params_chisel['coverage_flag']),
             'nside'      : int(params_fits.nside),
             'numin'      : float(params_fits.numin),
             'numax'      : float(params_fits.numax),
             'nbands'     : int(params_fits.nbands),
             'unit'       : str(params_fits.unit),
             'stokes'     : str(params_fits.stokes),
             'nameFG'     : str(params_path.filename_foregrounds),
             'nameM'      : str(params_path.filename_mask),
             'apply_mask' : bool(params_sims.apply_mask),
             'sims_format': sims_fmt,
             'dirpath_sims': str(params_path.dirpath_sims)}
nu_edges = hdata.nu_bins_vector(params_fits.numin, params_fits.numax, params_fits.nbands)['nu']

for j, jsim in enumerate(params_sims['realizations']):
    print('Job {} -- Sim: {}'.format(j+1, jsim))
    _d_ = hdata.load_sim(sim_dir = os.path.join(params_path['dirpath_sims'], jsim),
                         keys    = ['alm_hi_sim'], 
                         **params_path['sim_kwargs'])
    Mhi = hp.alm2map(list(_d_['alm_hi_sim']), params_fits.nside, pol=False)   # (nch, npix)
    del _d_       
    ###
    params_maps["getdata"] = "observed"
    params_cs, params_wt = cs.load(params_CS,params_WT)
    X  = dcopy(Mhi + Mfg)*MASK
    X  = cs.adaptation_maps(X, params_maps, params_path)
    Xr = cs.maps2CSmaps(    X, params_wt  , params_cs)
    ######[368]
    jseed = jsim.split('sim')[1]
    output_info['irealization'] = cxft.get_Lformat(L_=jseed)
    output_info['pathout_dir']  = os.path.join(output_info['pathout'],str(jsim))
    hdata.file_verification(output_info['pathout'],output_info['filename'],str(jsim))# creates sim<j>/
    #####
    if params_fits['save_format']=='h5':
        _remove_stale(output_info['pathout_dir'], 'fits')
        hdata.save_rec_h5(os.path.join(output_info['pathout_dir'], hdata.REC_H5),
                          rec   = {'extHI'    : Xr['reconstruction']['21cm'],
                                   'extFG'    : Xr['reconstruction']['foregrounds'],
                                   'mixmatrix': Xr['mixmatrix'],
                                   'nu'       : nu_edges},
                          attrs = dict(rec_attrs, realization=output_info['irealization']),
                          map_dtype = params_fits['map_dtype'])
    else:
        _remove_stale(output_info['pathout_dir'], 'h5')
        for ifield_name, ifield_data in zip(hdata.REC_KEYS,
                                            [Xr['reconstruction']['21cm'],
                                             Xr['reconstruction']['foregrounds'],
                                             Xr['mixmatrix']]):
            output_info['field'] = ifield_name
            jfilename = output_info['filename'].replace('L', output_info['irealization'])
            jfilename = jfilename.replace('field', output_info['field'])
            output_info['pathout_field'] = os.path.join(output_info['pathout_dir'], jfilename)
            cxft.savefits(data_=ifield_data, params_=output_info, save_mixmatrix=True, S_mixmatrix=Xr['mixmatrix'])  
    del Mhi, X, Xr        
    print()


if 1:
    print('\n------------------------------------------')
    print('END')
    print('------------------------------------------\n')
