import os, sys, time
import cross_functions_simulations as cxfs
import handling_data as hdata
import numpy as np
import argparse
import warnings
warnings.filterwarnings("ignore")
#sys.path.insert(1, '/data/AMARINS/CMBWLxHI-CODES/scripts')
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

#PATH2SCRIPTfiles
#PATH=os.getcwd()
PATH = os.path.dirname(os.path.abspath(__file__))#PATH='/data/AMARINS/LSSxHI-CODES/scripts'
###################################################################
# This part is for extracting information from parameters.ini file
###################################################################
timei       = time.time()
INI         = "generating_APS_leakage_estimation.ini"
name_params = os.path.join(PATH,INI)
config.read(name_params)
#######
#General
verbose = config.getboolean("General","verbose")
project = config.get(       "General","project")
prefix  = config.get(       "General","prefix")
#######
#dataset
nrealizations = config.getint(    "dataset","nrealizations")
ns            = config.getint(    "dataset","ns"           )
bins          = config.get(       "dataset","bins"         )
nu_min_correlated = config.getint("dataset","nu_min_correlated" )
nu_max_correlated = config.getint("dataset","nu_max_correlated" )
#######
#PATH
#theory
filepath_cross    = config.get("PATH","filepath_cross" )
#sims
dirpath_sims      = config.get("PATH","dirpath_sims" )
prefix_sims       = config.get("PATH","prefix_sims"  )
suffix_sims       = config.get("PATH","suffix_sims"  )
#estimated
dirpath_estimated = config.get("PATH","dirpath_estimated" )
#postprocessing
dirpath_postprocessing = config.get("PATH","dirpath_postprocessing" )
#output_dir
dirpath_output    = config.get("PATH","dirpath_output" )

###############################################################################
# You can modify any options in the parameters.ini file by the command terminal
###############################################################################
parser = argparse.ArgumentParser(description='Modify by the command terminal parameters in {} file'.format(INI))
######
#General
parser.add_argument('--verbose', action = 'store', dest = 'verbose', default = verbose, help = '', type=hdata.str2bool)
parser.add_argument('--project', action = 'store', dest = 'project', default = project, help = '')
parser.add_argument('--prefix' , action = 'store', dest = 'prefix' , default = prefix , help = '')
######
#dataset
parser.add_argument('--nrealizations', action = 'store', dest = 'nrealizations', default = nrealizations, help = '')
parser.add_argument('--ns'           , action = 'store', dest = 'ns'           , default = ns           , help = '')
parser.add_argument('--bins'         , action = 'store', dest = 'bins'         , default = bins         , help = '')
parser.add_argument('--nu_min_correlated', action = 'store', dest = 'nu_min_correlated', default = nu_min_correlated, help = '')
parser.add_argument('--nu_max_correlated', action = 'store', dest = 'nu_max_correlated', default = nu_max_correlated, help = '')
######
#PATH
#theory
parser.add_argument('--filepath_cross'      , action = 'store', dest = 'filepath_cross'      , default = filepath_cross      , help = '')
#sims
parser.add_argument('--dirpath_sims'        , action = 'store', dest = 'dirpath_sims'        , default = dirpath_sims        , help = '')
parser.add_argument('--prefix_sims'         , action = 'store', dest = 'prefix_sims'         , default = prefix_sims         , help = '')
parser.add_argument('--suffix_sims'         , action = 'store', dest = 'suffix_sims'         , default = suffix_sims         , help = '')
#estimated
parser.add_argument('--dirpath_estimated'   , action = 'store', dest = 'dirpath_estimated'   , default = dirpath_estimated   , help = '')
#postprocessing
parser.add_argument('--dirpath_postprocessing' , action = 'store', dest = 'dirpath_postprocessing' , default = dirpath_postprocessing , help = '')
#output_dir
parser.add_argument('--dirpath_output'      , action = 'store', dest = 'dirpath_output'      , default = dirpath_output      , help = '')


arguments = parser.parse_args()
###############################################################################
# Variables
###############################################################################
#General
verbose = arguments.verbose
project = str( arguments.project)
prefix  = str( arguments.prefix)
#########
#dataset
nrealizations = int( arguments.nrealizations)
ns            = int( arguments.ns)
bins          = str(arguments.bins)
nu_min_correlated = int( arguments.nu_min_correlated )
nu_max_correlated = int( arguments.nu_max_correlated )
#########
#PATH
#theory
filepath_cross  = str(arguments.filepath_cross)
#sims
dirpath_sims = str(arguments.dirpath_sims)
prefix_sims  = str(arguments.prefix_sims) or None
suffix_sims  = str(arguments.suffix_sims) or None
#estimated
dirpath_estimated      = str(arguments.dirpath_estimated)
#postprocessing
dirpath_postprocessing = str(arguments.dirpath_postprocessing)
#output_dir
dirpath_output         = str(arguments.dirpath_output)

dirpath_estimated      = os.path.join(dirpath_estimated     , "ns{}".format(ns))
dirpath_output         = os.path.join(dirpath_output        , "ns{}".format(ns))
dirpath_postprocessing = os.path.join(dirpath_postprocessing, "ns{}".format(ns))
#####################################################################################################################################################################
#####################################################################################################################################################################
params_general = {'project':project, 'verbose':verbose,'prefix':prefix, 
                  'nreals':nrealizations, 'ns':ns, 'bins_arg':bins,
                  'nu_min_correlated':nu_min_correlated, 'nu_max_correlated':nu_max_correlated}

params_path = {'filepath_cross':filepath_cross,
               'dirpath_sims'  :dirpath_sims,    
               'prefix_sims'   :prefix_sims,     'suffix_sims':suffix_sims,               
               'dirpath_estimated':dirpath_estimated, 
               'dirpath_output':dirpath_output,  
               'dirpath_postprocessing':dirpath_postprocessing, 
              }


if params_general['prefix']=="": params_general['prefix']=None
del project, prefix, nrealizations, ns, verbose
del filepath_cross, dirpath_sims, dirpath_estimated
del dirpath_output, dirpath_postprocessing
del bins, prefix_sims, suffix_sims, nu_min_correlated, nu_max_correlated

if params_general['verbose']:
    print('\n--Variables to be used:--')
    print(params_general)    
    print(params_path)
#########################################
#### simulation names: taken from the FG-removal folder, numeric order
#### +1: sim0 is loaded but left out of the mean
if params_general['verbose']:
    print('Loading the simulation names to be used...')
params_path['sim_names'] = hdata.sorted_sim_names(params_path['dirpath_estimated'],
                                                  params_general['nreals']+1)
if len(params_path['sim_names']) < 2:
    raise ValueError('need at least 2 sims (sim0 is excluded from the mean)')
    
#### galaxy bins (field2): read from the first simulation (txt or h5)
params_path['sim_kwargs'] = {'prefix':params_path['prefix_sims'],
                             'suffix':params_path['suffix_sims']}
_sim0_   = os.path.join(params_path['dirpath_sims'], params_path['sim_names'][0])
bins_all = hdata.sim_bins(_sim0_, **params_path['sim_kwargs'])

if params_general['bins_arg'].strip().lower()=='all':
    params_general['bins'] = bins_all
elif bins_all==[None]:
    raise ValueError('{}: single unlabelled galaxy bin; use bins = all'.format(params_path['dirpath_sims']))
else:
    params_general['bins'] = hdata.parse_bins(params_general['bins_arg'], max(bins_all)+1)
    hdata._bin_index(bins_all, params_general['bins'])   # raises if a bin is not in the sims

params_general['multi_bin'] = len(bins_all)>1
params_general['nbins']     = len(params_general['bins'])
bins_lbl = None if params_general['bins']==[None] else params_general['bins']
if params_general['verbose']:
    print('Simulations: {} format, galaxy bins {}'.format(
          hdata.sim_format(_sim0_, **params_path['sim_kwargs']), params_general['bins']))
del _sim0_, bins_all
#########################################
#### cx-theory (txt; '{b}' in the path -> one file per galaxy bin)
if params_general['verbose']: print('Loading the cross APS theory...')
clcx, ell_th          = hdata.load_theory_cross(params_path['filepath_cross'], bins=bins_lbl) # (nbins, nch, nell)
params_vars           = {'cl_cx': clcx}
params_general['nch'] = int(clcx.shape[1]) # channels are axis 1 now, not axis 0
del clcx
###############################[202]
#### simulated cross spectra HI x galaxy (txt or h5), selected bins only
timej  = time.time()
cl_sim = np.stack([ hdata.load_jsim(jsim           = jsim,
                                    keys           = ['cl_cross_sim'],
                                    params_general = params_general,
                                    params_path    = params_path)['cl_cross_sim']
                    for jsim in params_path['sim_names'] ])      # (nsims, nbins, nch, nell)

if cl_sim.shape[2]!=params_general['nch']: #basic checking
    raise ValueError('sims have {} channels, theory has {}'.format(cl_sim.shape[2], params_general['nch']))
if cl_sim.shape[3]!=ell_th.size: #basic checking
    raise ValueError('sims have {} multipoles, theory has {}'.format(cl_sim.shape[3], ell_th.size))

params_vars['cl_cx_sim_mean'] = cl_sim[1:].mean(axis=0)          # (nbins, nch, nell); sim0 excluded
if params_general['verbose']:
    print('Loaded {} sims of cl_cross_sim: {:.2f} seg'.format(cl_sim.shape[0], time.time()-timej))
del cl_sim, timej

###
# FG-removal filter of the first realization (FITS or h5)
_jrec_ = os.path.join(params_path['dirpath_estimated'], params_path['sim_names'][0])
_A_    = hdata.load_rec(_jrec_, keys=['mixmatrix'])['mixmatrix']   # (nch, ns)
params_vars['filter_matrix_L0'] = _A_@np.linalg.inv(_A_.T@_A_)@_A_.T   # (nch, nch)
del _jrec_, _A_

###
# leakage: filter applied to the cross spectra, per galaxy bin
if not 0 <= params_general['nu_min_correlated'] <= params_general['nu_max_correlated'] < params_general['nch']:
    raise ValueError('nu_min/max_correlated must be within 0..{}'.format(params_general['nch']-1))
nu_min, nu_max = params_general['nu_min_correlated'], params_general['nu_max_correlated']
cl_cx_th       = np.zeros_like(params_vars['cl_cx'])
cl_cx_th[:, nu_min:nu_max+1] = params_vars['cl_cx'][:, nu_min:nu_max+1]    # channels are axis 1
W             = params_vars['filter_matrix_L0']
cl_cx_lkg_th  = np.einsum('ij,bjl->bil', W, cl_cx_th)                     # (nbins, nch, nell)
cl_cx_lkg_sim = np.einsum('ij,bjl->bil', W, params_vars['cl_cx_sim_mean'])
del cl_cx_th, W

print('\n------------------------------------------------------------------')
cxfs.verification_dir(dirname="", path=params_path['dirpath_output'], clear=False, verbose=False)
for ib, gb in enumerate(params_general['bins']):
    for name, cl in (('leakage_theory', cl_cx_lkg_th), ('leakage_sim', cl_cx_lkg_sim)):
        cxfs.savedata_from_dict(Cl_      = np.vstack(( ell_th, cl[ib] )),
                                filename = name+hdata.bin_tag(gb, params_general),
                                path     = params_path['dirpath_output'],
                                prefix   = params_general['prefix'], clear=False)
if params_general['verbose']: print('Saved (leakage_theory, leakage_sim) at: {}'.format(params_path['dirpath_output']))        

###############################
### OVER                    
print('\n------------------------------------------------------------------')
if params_general['verbose']: print('Total processing time: {0:.2f} seg'.format(time.time()-timei)) 
if 1:
    print('===================================================================')    
    print('END')
    print('===================================================================\n')






