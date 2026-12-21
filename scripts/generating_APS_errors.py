import os, sys, time
from copy import deepcopy as dcopy
import argparse
import configparser
import numpy as np
import pymaster as nmt
import h5py
import handling_data as hdata
import cross_functions_theory as cxft
import cross_functions_theory_4forecast as c4ft
import warnings
warnings.filterwarnings("ignore")

#####################################################################################################
if 1:
    print('\n===================================================================')
    print('===================================================================')
    print('Starting the code...')
    print('===================================================================')    
    print('===================================================================\n')
#####################################################################################################
# Check the python version and import configparser
#####################################################################################################
if sys.version_info[0]==2:
	import ConfigParser
	config = ConfigParser.RawConfigParser()
elif sys.version_info[0]==3:
	import configparser
	config = configparser.ConfigParser()

PATH = os.path.dirname(os.path.abspath(__file__))
###################################################################
# This part is for extracting information from parameters.ini file
###################################################################
timei       = time.time()
INI         = "generating_APS_errors.ini"
name_params = os.path.join(PATH,INI)
config.read(name_params)
#######
#General
verbose = config.getboolean("General","verbose")
project = config.get(       "General","project")
#######
#dataset
nrealizations = config.getint(    "dataset","nrealizations")
exclude_sim0  = config.getboolean("dataset","exclude_sim0" )
g_bin         = config.getint(    "dataset","g_bin" )
fsky          = config.getfloat(  "dataset","fsky")
#######
#simulations
nside           = config.getint("Simulations","nside" )
lmin            = config.getint("Simulations","lmin" )
lmax            = config.getint("Simulations","lmax" )
namaster_delell = config.getint("Simulations","namaster_delell" )
#######
#Instrument
include_noise = config.getboolean( "Instrument","include_noise" )
include_beam  = config.getboolean( "Instrument","include_beam" )
############
#HI
numin       = config.getint(   "HI" , "numin"       )
numax       = config.getint(   "HI" , "numax"       )
nbands      = config.getint(   "HI" , "nbands"      )
fwhm_arcmin = config.getfloat( "HI" , "fwhm_arcmin" )
sigma_pix   = config.getfloat( "HI" , "sigma_pix"   )
############
#Galaxy
survey_name   = config.get( "Galaxy" , "survey_name"   )
data_release  = config.get( "Galaxy" , "data_release"  )
type_of_field = config.get( "Galaxy" , "type_of_field" )
path_to_file  = config.get( "Galaxy" , "path_to_file"  )
ntomos        = config.getint(   "Galaxy" , "ntomos"        )
sigmaz        = config.getfloat( "Galaxy" , "sigmaz"        )
############
#TF
apply_tf          = config.getboolean( "TF" , "apply_tf"  )
dirpath_tf        = config.get( "TF" , "dirpath_tf"       )
filename_tf_hi    = config.get( "TF" , "filename_tf_hi"   )
filename_tf_gxhi  = config.get( "TF" , "filename_tf_gxhi" )
############
#PATH
dirpath_postprocessed = config.get( "PATH" , "dirpath_postprocessed" )
dirpath_sims          = config.get( "PATH" , "dirpath_sims"          )
filepath_cross        = config.get( "PATH" , "filepath_cross"        )
dirpath_output        = config.get( "PATH" , "dirpath_output"        )
############
#Outputs
save_hi   = config.getboolean( "Outputs" , "save_hi"   )
save_g    = config.getboolean( "Outputs" , "save_g"    )
save_gxhi = config.getboolean( "Outputs" , "save_gxhi" )

###############################################################################
# You can modify any options in the parameters.ini file by the command terminal
###############################################################################
parser = argparse.ArgumentParser(description='Modify by the command terminal parameters in {} file'.format(INI))

#General
parser.add_argument('--verbose'   , action = 'store', dest = 'verbose'  , default = verbose  , help = '', type=hdata.str2bool)
parser.add_argument('--project', action = 'store', dest = 'project', default = project, help = '')
######
#dataset
parser.add_argument('--nrealizations', action = 'store', dest = 'nrealizations', default = nrealizations, help = '')
parser.add_argument('--exclude_sim0' , action = 'store', dest = 'exclude_sim0' , default = exclude_sim0 , help = '', type=hdata.str2bool)
parser.add_argument('--g_bin'        , action = 'store', dest = 'g_bin'        , default = g_bin        , help = '') 
parser.add_argument('--fsky'         , action = 'store', dest = 'fsky'         , default = fsky         , help = '')

#####
#SIMULATIONS
parser.add_argument('--nside'          , action = 'store', dest = 'nside'          , default = nside, help = '')
parser.add_argument('--lmin'           , action = 'store', dest = 'lmin'           , default = lmin, help = '')
parser.add_argument('--lmax'           , action = 'store', dest = 'lmax'           , default = lmax, help = '')
parser.add_argument('--namaster_delell', action = 'store', dest = 'namaster_delell', default = namaster_delell, help = '')
######
#Instrument
parser.add_argument('--include_noise'  , action = 'store', dest = 'include_noise'  , default = include_noise, help = '', type=hdata.str2bool)
parser.add_argument('--include_beam'   , action = 'store', dest = 'include_beam'   , default = include_beam,  help = '', type=hdata.str2bool)

#HI
parser.add_argument('--numin'      , action = 'store', dest = 'numin'       , default = numin      , help = '')
parser.add_argument('--numax'      , action = 'store', dest = 'numax'       , default = numax      , help = '')
parser.add_argument('--nbands'     , action = 'store', dest = 'nbands'      , default = nbands     , help = '')
parser.add_argument('--fwhm_arcmin', action = 'store', dest = 'fwhm_arcmin' , default = fwhm_arcmin, help = '')
parser.add_argument('--sigma_pix'  , action = 'store', dest = 'sigma_pix'   , default = sigma_pix  , help = '')

#Galaxy
parser.add_argument('--survey_name'  , action = 'store', dest = 'survey_name'  , default = survey_name  , help = '')
parser.add_argument('--data_release' , action = 'store', dest = 'data_release' , default = data_release , help = '')
parser.add_argument('--type_of_field', action = 'store', dest = 'type_of_field', default = type_of_field, help = '')
parser.add_argument('--path_to_file' , action = 'store', dest = 'path_to_file' , default = path_to_file , help = '')
parser.add_argument('--ntomos'       , action = 'store', dest = 'ntomos'       , default = ntomos       , help = '')
parser.add_argument('--sigmaz'       , action = 'store', dest = 'sigmaz'       , default = sigmaz       , help = '')

#TF
parser.add_argument('--apply_tf'        , action = 'store', dest = 'apply_tf'        , default = apply_tf                   , help = '', type=hdata.str2bool)
parser.add_argument('--dirpath_tf'      , action = 'store', dest = 'dirpath_tf'      , default = dirpath_tf                 , help = '')
parser.add_argument('--filename_tf_hi'  , action = 'store', dest = 'filename_tf_hi'  , default = filename_tf_hi  , help = '')
parser.add_argument('--filename_tf_gxhi', action = 'store', dest = 'filename_tf_gxhi', default = filename_tf_gxhi, help = '')

#PATH
parser.add_argument('--dirpath_postprocessed', action = 'store', dest = 'dirpath_postprocessed', default = dirpath_postprocessed, help = '')
parser.add_argument('--dirpath_sims'         , action = 'store', dest = 'dirpath_sims'         , default = dirpath_sims         , help = '')
parser.add_argument('--filepath_cross'       , action = 'store', dest = 'filepath_cross'       , default = filepath_cross       , help = '')
parser.add_argument('--dirpath_output'       , action = 'store', dest = 'dirpath_output'       , default = dirpath_output       , help = '')

#Outputs
parser.add_argument('--save_hi'   , action = 'store', dest = 'save_hi'  , default = save_hi  , help = '', type=hdata.str2bool)
parser.add_argument('--save_g'    , action = 'store', dest = 'save_g'   , default = save_g   , help = '', type=hdata.str2bool)
parser.add_argument('--save_gxhi' , action = 'store', dest = 'save_gxhi', default = save_gxhi, help = '', type=hdata.str2bool)

arguments = parser.parse_args()
###############################################################################
# Variables
###############################################################################
#General
verbose = bool(arguments.verbose)
project = str( arguments.project)
#dataset
nrealizations = int( arguments.nrealizations)
exclude_sim0  = bool( arguments.exclude_sim0)
g_bin         = int(  arguments.g_bin)
fsky          = float( arguments.fsky)
#Simulations
nside = int( arguments.nside )
lmin = int( arguments.lmin )
lmax = int( arguments.lmax )
namaster_delell = int( arguments.namaster_delell )
#Instrument
include_noise = bool(arguments.include_noise)
include_beam  = bool(arguments.include_beam )
#HI
numin       = int(arguments.numin)
numax       = int(arguments.numax)
nbands      = int(arguments.nbands)
fwhm_arcmin = float(arguments.fwhm_arcmin)
sigma_pix   = float(arguments.sigma_pix)
#Galaxy
survey_name   = str(arguments.survey_name)
data_release  = str(arguments.data_release)
type_of_field = str(arguments.type_of_field)
path_to_file  = str(arguments.path_to_file)
ntomos        = int(arguments.ntomos)
sigmaz        = float(arguments.sigmaz)
#TF
apply_tf         = bool(arguments.apply_tf        )
dirpath_tf       = str( arguments.dirpath_tf      )
filename_tf_hi   = str( arguments.filename_tf_hi  )
filename_tf_gxhi = str( arguments.filename_tf_gxhi)
#PATH
dirpath_postprocessed= str(arguments.dirpath_postprocessed)
dirpath_sims         = str(arguments.dirpath_sims         )
filepath_cross       = str(arguments.filepath_cross       )
dirpath_output       = str(arguments.dirpath_output       )
#Outputs
save_hi   = bool(arguments.save_hi  )
save_g    = bool(arguments.save_g   )
save_gxhi = bool(arguments.save_gxhi)
#####################################################################################################
nell     = 3*nside
b_nmt    = nmt.NmtBin.from_nside_linear(nside, nlb=namaster_delell)
leff     = b_nmt.get_effective_ells()
mask_nmt = (leff>=lmin)*(leff<=lmax)

names = hdata.sorted_sim_names(os.path.join(dirpath_postprocessed, 'estimated'))
if exclude_sim0:    names = [n for n in names if n!='sim0']
if nrealizations>0: names = names[:nrealizations]
nreal = len(names)

bins_all = hdata.sim_bins(os.path.join(dirpath_sims, 'sim0'))
ig       = hdata._bin_index(bins_all, [g_bin])[0]                   # column of g_bin in cl_field2_*.txt
tag      = hdata.bin_tag(g_bin, {'multi_bin': len(bins_all)>1})     # '_bin1'
CROSS_HI_BINS = {0:[0,1,2,3], 
                 1:[4,5,6,7,8,9], 
                 2:[10,11,12,13,14], 
                 3:[15,16,17,18],
                 4:[18,19,20,21], 
                 5:[22,23,24], 
                 6:[25,26,27], 
                 7:[28,29], 
                 8:[28,29]} 
cross_hi_bins = np.array(CROSS_HI_BINS[g_bin])
if verbose: print('realizations: {} ({} ... {}) | g_bin {} -> column {} | tag "{}"'.format(nreal, names[0], names[-1], g_bin, ig, tag))
#####################################################################################################
#HELPERS
def read_pp(path):
    data = np.atleast_2d(np.loadtxt(path).T)#[l,col1,col2,...]
    if data[0,0]!=0 or data.shape[1]<nell:
        raise ValueError('{}: must start at l=0 and have >= {} multipoles'.format(path, nell))
    return data[1:, :nell]

def stack_pp(origin, fname):
    return np.stack([read_pp(os.path.join(dirpath_postprocessed, origin, n, fname)) for n in names])
#####################################################################################################
c1_th = read_pp(os.path.join(dirpath_postprocessed, 'theory', 'cl_field1_th.txt'))
c2_th = read_pp(os.path.join(dirpath_postprocessed, 'theory', 'cl_field2_th.txt'))[ig]
cx_th, ell_cx = hdata.load_theory_cross(filepath_cross, bins=[g_bin])
if ell_cx[0]!=0 or ell_cx.size<nell:
    raise ValueError('cross theory must start at l=0 and have >= {} multipoles'.format(nell))
cx_th = cx_th[0][:, :nell]

c1_sim = stack_pp('simulations', 'cl_field1_sim.txt')
c2_sim = stack_pp('simulations', 'cl_field2_sim.txt')[:, ig]
cx_sim = stack_pp('simulations', 'cl_cx_field1_field2_sim_sim'+tag+'.txt')
c1_est = stack_pp('estimated',   'cl_field1_rec.txt')
cx_est = stack_pp('cross',       'cl_cx_field1_field2_rec_sim'+tag+'.txt')
nch    = c1_th.shape[0]

if apply_tf:
    c1_est_unc, cx_est_unc = dcopy(c1_est), dcopy(cx_est)
    #################################################################################################
    #HELPERS -- loading transfer function (tf)
    def load_tf(path):
        with h5py.File(path, 'r') as f:
            d = {k: f[k][()] for k in f.keys()}
        rows = {int(c): np.nan_to_num(r,nan=0.,posinf=0.,neginf=0.) for c,r in zip(d['hi_bins'],d['alpha'])}
        if {r.size for r in rows.values()}!={nell}:
            raise ValueError('{}: TF has {} multipoles, expected {}'.format(path, {r.size for r in rows.values()}, nell))
        return d, rows
    #################################################################################################
    _,    alpha_ch_rows = load_tf(os.path.join(dirpath_tf, filename_tf_hi))
    d_cx, alpha_cx_rows = load_tf(os.path.join(dirpath_tf, filename_tf_gxhi.format(b=g_bin)))
    if int(d_cx['g_bin'])!=g_bin:
        raise ValueError('TF file is for g_bin {}, not {}'.format(d_cx['g_bin'], g_bin))
    missing = [int(c) for c in cross_hi_bins if int(c) not in alpha_cx_rows]
    if missing:
        raise ValueError('cross_hi_bins {} not in the TF file'.format(missing))

    for c, row in alpha_ch_rows.items(): 
        c1_est[:,c] *= alpha_ch_rows[int(c)]#*= row
    for c in cross_hi_bins:              
        cx_est[:,c] *= alpha_cx_rows[int(c)]
    del d_cx
#####################################################################################################
pars_survey = cxft.load_survey_parameters(survey_name  = survey_name,
                                          data_release = data_release,
                                          type_field   = type_of_field,
                                          path_file    = path_to_file)
pars_survey['nbins']   = ntomos
pars_survey['sigma_z'] = sigmaz

z = np.zeros(nell)
if include_noise:
    nl_hi = c4ft.noise_hydrogen(sigma_pix=sigma_pix, nside=nside, f_sky=1, smoothed=True)
    nl_g  = c4ft.noise_clustering(pars_survey=pars_survey, nside=nside)
else:
    nl_hi = nl_g = z
fwhm_hi = fwhm_arcmin         if include_beam else 0
fwhm_g  = pars_survey['fwhm'] if include_beam else 0
if verbose: print('Nl_hi {:.3e} | Nl_g {:.3e} | fwhm_hi (arcmin) {} | fwhm_g (arcmin) {}'.format(nl_hi[0], nl_g[0], fwhm_hi, fwhm_g))
#####################################################################################################
#HELPERS-- biining & cosmic variance
def bin_cl(cl):                                            # (..., nell) -> (..., nbins)
    return b_nmt.bin_cell(cl.reshape(-1, nell)).reshape(cl.shape[:-1]+(-1,))

def knox(c1, c2, cx, nl1, nl2, fw1, fw2):#from L. Knox paper
    return c4ft.cosmic_variance_ibin(clf1_=c1, clf2_=c2, clcx_=cx, nlf1_=nl1, nlf2_=nl2, nlcx_=z,
                                     fwhmf1_=fw1, fwhmf2_=fw2, fwhmcx_=None,
                                     l_eff=leff, delta_ell=namaster_delell, b_nmt=b_nmt, fsky=fsky)
def cv(c1, c2, cx, kw):# (nch, nell) -> (nch, nbins)
    return np.array([knox(c1[i], c2[i], cx[i], **kw) for i in range(c1.shape[0])])

def theory(c1, c2, cx, kw):
    return {'cl': bin_cl(cx), 'errcl_cv': cv(c1, c2, cx, kw), 'errcl_cv_signal': cv(c1, c2, cx, kw0)}

def summary(real, c1, c2, cx, kw):
    '''real: (nreal, nch, nell); c1, c2, cx: (nch, nell) mean spectra used in Knox'''
    return {'cl'             : bin_cl(real.mean(0)),
            'errcl_std'      : bin_cl(real).std(axis=0, ddof=1),
            'errcl_cv'       : cv(c1, c2, cx, kw),
            'errcl_cv_signal': cv(c1, c2, cx, kw0)}    
#####################################################################################################
kw_hi = dict(nl1=nl_hi, nl2=nl_hi, fw1=fwhm_hi, fw2=fwhm_hi)
kw_g  = dict(nl1=nl_g , nl2=nl_g , fw1=fwhm_g , fw2=fwhm_g )
kw_cx = dict(nl1=nl_hi, nl2=nl_g , fw1=fwhm_hi, fw2=fwhm_g )
kw0   = dict(nl1=z    , nl2=z    , fw1=0      , fw2=0      )    # signal only
#####################################################################################################
g2  = lambda c: np.broadcast_to(c, (nch, nell))           # galaxy auto repeated for every HI channel
m1s, m2s, mxs = c1_sim.mean(0), c2_sim.mean(0), cx_sim.mean(0)
m1e, mxe      = c1_est.mean(0), cx_est.mean(0)

res = {'HIxHI': {}, 'gxg': {}, 'gxHI': {}}
res['HIxHI']['theory']    = theory(c1_th, c1_th, c1_th, kw_hi)
res['HIxHI']['simulated'] = summary(c1_sim, m1s, m1s, m1s, kw_hi)
res['HIxHI']['estimated'] = summary(c1_est, m1e, m1e, m1e, kw_hi)
res['gxg'  ]['theory']    = theory(c2_th[None], c2_th[None], c2_th[None], kw_g)
res['gxg'  ]['simulated'] = summary(c2_sim[:, None], m2s[None], m2s[None], m2s[None], kw_g)
res['gxHI' ]['theory']    = theory(c1_th, g2(c2_th), cx_th, kw_cx)
res['gxHI' ]['simulated'] = summary(cx_sim, m1s, g2(m2s), mxs, kw_cx)
res['gxHI' ]['estimated'] = summary(cx_est, m1e, g2(m2s), mxe, kw_cx)
if apply_tf:
    m1u, mxu = c1_est_unc.mean(0), cx_est_unc.mean(0)
    res['HIxHI']['estimated_uncorrected'] = summary(c1_est_unc, m1u, m1u, m1u, kw_hi)
    res['gxHI' ]['estimated_uncorrected'] = summary(cx_est_unc, m1u, g2(m2s), mxu, kw_cx)
#####################################################################################################    
attrs = {'nreal': nreal, 'exclude_sim0': exclude_sim0, 'fsky': fsky, 'delell': namaster_delell,
         'apply_tf': apply_tf, 'g_bin': g_bin, 'cross_hi_bins': cross_hi_bins,
         'include_noise': include_noise, 'include_beam': include_beam,
         'sigma_pix': sigma_pix, 'fwhm_hi': fwhm_hi, 'fwhm_g': fwhm_g,
         'n_gal': pars_survey['n_gal'], 'ntomos': ntomos}
#####################################################################################################
#HELPERS--saving
def save_h5(path, out, channels):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.create_dataset('l', data=leff[mask_nmt])
        f.create_dataset('channels', data=channels)
        for k, v in out.items(): f.create_dataset(k, data=v[..., mask_nmt])
        f.attrs.update(attrs)
    if verbose: print('saved', path)

files = {'HIxHI': ('cl_HIxHI_delell{d}_{o}.h5'      , np.arange(nch), save_hi  ),
         'gxg'  : ('cl_gxg_bin{b}_delell{d}_{o}.h5' , [g_bin]       , save_g   ),
         'gxHI' : ('cl_gxHI_bin{b}_delell{d}_{o}.h5', np.arange(nch), save_gxhi)}
for spec, (fname, chans, do) in files.items():
    if not do: continue
    for origin, out in res[spec].items():
        save_h5(os.path.join(dirpath_output, fname.format(b=g_bin, d=namaster_delell, o=origin)), out, chans)

print('END | running time: {} min'.format(np.around((time.time()-timei)/60, decimals=2)))