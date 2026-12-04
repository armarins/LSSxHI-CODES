#sys.path.insert(1, os.getcwd())
import os, sys, time
from copy import deepcopy as dcopy
import cross_functions_theory as cxft  #<------------------
import cross_functions_theory_nonlimber as cnlb  #<------------------ non-limber
import cross_functions_theory_4forecast as c4ft  #<----- only to calcualate the kernels W
import handling_data  as hdata
import numpy as np
#import pandas as pd
import camb
from   camb import model, initialpower
import json
import argparse
import warnings
warnings.filterwarnings("ignore")	
###########################################################################################
###########################################################################################
# TO-DO:
#- remove selection for field 1
###########################################################################################
# Check the python version and import configparser
###########################################################################################
if sys.version_info[0]==2:
	import ConfigParser
	config = ConfigParser.RawConfigParser()
elif sys.version_info[0]==3:
	import configparser
	config = configparser.ConfigParser()
###########################################################################################
###################################################################
# This part is for extracting information from parameters.ini file
###################################################################
timei       = time.time()
PATH        = "/Users/alessandromarins/Programmation/LSSxHI-CODES/scripts"
INI         = "generating_APS_theory_nonlimber.ini"
name_params = os.path.join(PATH,INI)
config.read(name_params)
#General
verbose   = config.getboolean("General","verbose" )
threshold = config.getfloat(  "General","threshold")
#sphBessel = config.get(       "General","sphBessel")
#Cosmology
ombh2   = config.getfloat("Cosmology","ombh2")
omch2   = config.getfloat("Cosmology","omch2")
H0      = config.getfloat("Cosmology","H0")
ns      = config.getfloat("Cosmology","ns")
As      = config.getfloat("Cosmology","As")
mnu     = config.getfloat("Cosmology","mnu")
w0      = config.getfloat("Cosmology","w0")
wa      = config.getfloat("Cosmology","wa")
DE_model= config.get(     "Cosmology","DE_model")
#CAMB
zmin_integration_camb   = config.getfloat(  "CAMB","zmin_integration_camb"  )
zmax_integration_camb   = config.getfloat(  "CAMB","zmax_integration_camb"  )
zsteps_integration_camb = config.getint(    "CAMB","zsteps_integration_camb")
kmax                    = config.getfloat(  "CAMB","kmax"                   )
minkh                   = config.getfloat(  "CAMB","minkh"                  )
maxkh                   = config.getfloat(  "CAMB","maxkh"                  )
npoints                 = config.getint(    "CAMB","npoints"                )
Pk_nonlinear            = config.getboolean("CAMB","Pk_nonlinear"           )
halofit_version         = config.get(       "CAMB","halofit_version"        )
accuracyBoost           = config.get(       "CAMB","accuracyBoost"          )
lsampleBoost            = config.get(       "CAMB","lsampleBoost"           )
laccuracyBoost          = config.get(       "CAMB","laccuracyBoost"         )
save_Pk                 = config.getboolean("CAMB","save_Pk"                )
save_Pk_at_z            = config.get(       "CAMB","save_Pk_at_z"           )
save_Pk_at_z            = np.array([float(item.strip()) for item in save_Pk_at_z.split(',')])

#load_Pk                = config.getboolean("CAMB","load_Pk"               )
#path_to_Pk             = config.get(       "CAMB","path_to_Pk"            )
#path_to_hubble_z      nprocs = comm.Get_size() = config.get(       "CAMB","path_to_hubble_z"      )
#path_to_comovel_dist_z = config.get(       "CAMB","path_to_comovel_dist_z")
############
#APS
field_1             = config.get(        "APS","field_1"            )
field_2             = config.get(        "APS","field_2"            )
l_min               = config.getint(     "APS","l_min"              )
l_max               = config.getint(     "APS","l_max"              )
generate_cl_f1      = config.getboolean( "APS","generate_cl_f1"     )
generate_cl_f2      = config.getboolean( "APS","generate_cl_f2"     )
generate_cl_f1f2    = config.getboolean( "APS","generate_cl_f1f2"   )
generate_cl_f1f1    = config.getboolean( "APS","generate_cl_f1f1"   )
generate_cl_f2f2    = config.getboolean( "APS","generate_cl_f2f2"   )
pathout             = config.get(        "APS","pathout"            )
prefix              = config.get(        "APS","prefix"             )
suffix              = config.get(        "APS","suffix"             )
############
#SHEAR-survey
path_to_shear_params_file = config.get(        "SHEAR","path_to_shear_params_file")
survey_shear              = config.get(        "SHEAR","survey_shear"             )
dataset_shear             = config.get(        "SHEAR","dataset_shear"            )
binning_shear             = config.getboolean( "SHEAR","binning_shear"            )
parameters_shear_set      = config.get(        "SHEAR","parameters_shear_set"     )
photometric_shear_lkl     = config.get(        "SHEAR","photometric_shear_lkl"    )
bin_to_use_shear          = config.getint(     "SHEAR","bin_to_use_shear"         )
include_ia                = config.getboolean( "SHEAR","include_ia"               )
L_model                   = config.get(        "SHEAR","L_model"                  )
L_value                   = config.getfloat(   "SHEAR","L_value"                  )
path_to_L_file            = config.get(        "SHEAR","path_to_L_file"           )
F_model                   = config.get(        "SHEAR","F_model"                  )
F_value                   = config.getfloat(   "SHEAR","F_value"                  )
path_to_F_file            = config.get(        "SHEAR","path_to_F_file"           )
beta_IA                   = config.getfloat(   "SHEAR","beta_IA"                  )
eta_IA                    = config.getfloat(   "SHEAR","eta_IA"                   )
#Changing the yaml file
#None values will not change the standard value
nbins_shear               = config.getint(     "SHEAR","nbins_shear"              )
sigmaz_shear              = config.getfloat(   "SHEAR","sigmaz_shear"             )

############
#COUNT-survey
path_to_count_params_file = config.get(        "COUNT","path_to_count_params_file")
survey_count              = config.get(        "COUNT","survey_count"             )
dataset_count             = config.get(        "COUNT","dataset_count"            )
mode_count                = config.get(        "COUNT","mode_count"               )
bias_model                = config.get(        "COUNT","bias_model"               )
bias_value                = config.getfloat(   "COUNT","bias_value"               )
path_to_bias_file         = config.get(        "COUNT","path_to_bias_file"        )
binning_count             = config.getboolean( "COUNT","binning_count"            )
parameters_count_set      = config.get(        "COUNT","parameters_count_set"     )
photometric_count_lkl     = config.get(        "COUNT","photometric_count_lkl"    )
bin_to_use_count          = config.get(        "COUNT","bin_to_use_count"         )
include_rsd_Gal           = config.getboolean( "COUNT","include_rsd_Gal"          )
include_mb_Gal            = config.getboolean( "COUNT","include_mb_Gal"           )
mu_rsd                    = config.getfloat(   "COUNT","mu_rsd"                   )
slope_s_model             = config.get(        "COUNT","slope_s_model"            )
slope_s_value             = config.getfloat(   "COUNT","slope_s_value"            )
path_to_slope_s_file      = config.get(        "COUNT","path_to_slope_s_file"     )
#Changing the yaml file
#None values will not change the standard value
nbins_count               = config.getint(     "COUNT","nbins_count"              )
sigmaz_count              = config.getfloat(   "COUNT","sigmaz_count"             )
#zbins_edges_count         = config.get(        "COUNT","zbins_edges_count"        )  
############
#IM-survey
#binning_used       = config.get("survey","binning_used")
freq_min        = config.getfloat("IM","freq_min")
freq_max        = config.getfloat("IM","freq_max")
nchannels       = config.getint(  "IM","nchannels")
#window_function_HI = config.get(     "IM","window_function_HI")
#21cm
omegaHI_model  = config.get(       "21cm", "OmegaHI_model")
biasHI_model   = config.get(       "21cm", "biasHI_model" )
fit_omegaHI    = config.getboolean("21cm", "fit_omegaHI"  )
fit_biasHI     = config.getboolean("21cm", "fit_biasHI"   )
fit_omegaHI    = False
fit_biasHI     = False
omegaHI        = config.get("21cm","omegaHI")
biasHI         = config.get("21cm","biasHI")
include_rsd_HI = config.getboolean('21cm','include_rsd_HI')

############
#NonLIMBER
l_limber_switch = config.getint(  "NonLimber","l_limber_switch")
nz_field1       = config.getint(  "NonLimber","nz_field1"      )
nz_field2       = config.getint(  "NonLimber","nz_field2"      )
k_min           = config.getfloat("NonLimber","k_min"          )
k_max           = config.getfloat("NonLimber","k_max"          )
k_split         = config.getfloat("NonLimber","k_split"        )
nk_log          = config.getint(  "NonLimber","nk_log"         )
npp_k           = config.getint(  "NonLimber","npp_k"          )
r_switch_tol    = config.getfloat("NonLimber", "r_switch_tol"  )
###############################################################################
# You can modify any options in the parameters.ini file by the command terminal
###############################################################################
parser = argparse.ArgumentParser(description='Modify by the command terminal parameters in {} file'.format(INI))

#General
parser.add_argument('--verbose'   , action = 'store', dest = 'verbose'  , default = verbose  , help = '',type=hdata.str2bool)
parser.add_argument('--threshold' , action = 'store', dest = 'threshold', default = threshold, help = '')
#parser.add_argument('--sphBessel' , action = 'store', dest = 'sphBessel', default = sphBessel, help = '')

#Cosmology
parser.add_argument('--ombh2'   , action = 'store', dest = 'ombh2'   , default = ombh2   , help = '')
parser.add_argument('--omch2'   , action = 'store', dest = 'omch2'   , default = omch2   , help = '')
parser.add_argument('--H0'      , action = 'store', dest = 'H0'      , default = H0      , help = '')
parser.add_argument('--ns'      , action = 'store', dest = 'ns'      , default = ns      , help = '')
parser.add_argument('--As'      , action = 'store', dest = 'As'      , default = As      , help = '')
parser.add_argument('--mnu'     , action = 'store', dest = 'mnu'     , default = mnu     , help = '')
parser.add_argument('--w0'      , action = 'store', dest = 'w0'      , default = w0      , help = '')
parser.add_argument('--wa'      , action = 'store', dest = 'wa'      , default = wa      , help = '')
parser.add_argument('--DE_model', action = 'store', dest = 'DE_model', default = DE_model, help = '')

#CAMB
parser.add_argument('--zmin_integration_camb'  , action = 'store', dest = 'zmin_integration_camb'  , default = zmin_integration_camb  , help = '')
parser.add_argument('--zmax_integration_camb'  , action = 'store', dest = 'zmax_integration_camb'  , default = zmax_integration_camb  , help = '')
parser.add_argument('--zsteps_integration_camb', action = 'store', dest = 'zsteps_integration_camb', default = zsteps_integration_camb, help = '')
parser.add_argument('--kmax'           , action = 'store', dest = 'kmax'           , default = kmax           , help = '')
parser.add_argument('--minkh'          , action = 'store', dest = 'minkh'          , default = minkh          , help = '')
parser.add_argument('--maxkh'          , action = 'store', dest = 'maxkh'          , default = maxkh          , help = '')
parser.add_argument('--npoints'        , action = 'store', dest = 'npoints'        , default = npoints        , help = '')
parser.add_argument('--Pk_nonlinear'   , action = 'store', dest = 'Pk_nonlinear'   , default = Pk_nonlinear   , help = '', type=hdata.str2bool)
parser.add_argument('--halofit_version', action = 'store', dest = 'halofit_version', default = halofit_version, help = '')
parser.add_argument('--accuracyBoost'  , action = 'store', dest = 'accuracyBoost'  , default = accuracyBoost  , help = '')
parser.add_argument('--lsampleBoost'   , action = 'store', dest = 'lsampleBoost'   , default = lsampleBoost   , help = '')
parser.add_argument('--laccuracyBoost' , action = 'store', dest = 'laccuracyBoost' , default = laccuracyBoost , help = '')
parser.add_argument('--save_Pk'        , action = 'store', dest = 'save_Pk'        , default = save_Pk        , help = '', type=hdata.str2bool)
#parser.add_argument('--save_Pk_at_z'   , action = 'store', dest = 'save_Pk_at_z'   , default = save_Pk_at_z   , help = '')
parser.add_argument('--save_Pk_at_z'   , action = 'store', dest = 'save_Pk_at_z'   , default = save_Pk_at_z   , nargs='+', type=float)#,  help='List of numbers (space separated)')

#parser.add_argument('--load_Pk'               , action = 'store', dest = 'load_Pk'               , default = load_Pk               , help = '')
#parser.add_argument('--path_to_Pk'            , action = 'store', dest = 'path_to_Pk'            , default = path_to_Pk            , help = '')
#parser.add_argument('--path_to_hubble_z'      , action = 'store', dest = 'path_to_hubble_z'      , default = path_to_hubble_z      , help = '')
#parser.add_argument('--path_to_comovel_dist_z', action = 'store', dest = 'path_to_comovel_dist_z', default = path_to_comovel_dist_z, help = '')

#APS
parser.add_argument('--field_1' , action = 'store', dest = 'field_1' , default = field_1 , help = '')
parser.add_argument('--field_2' , action = 'store', dest = 'field_2' , default = field_2 , help = '')
parser.add_argument('--l_min'   , action = 'store', dest = 'l_min'   , default = l_min   , help = '')
parser.add_argument('--l_max'   , action = 'store', dest = 'l_max'   , default = l_max   , help = '')
parser.add_argument('--generate_cl_f1'   , action = 'store', dest = 'generate_cl_f1'   , default = generate_cl_f1   , help = '', type=hdata.str2bool)
parser.add_argument('--generate_cl_f2'   , action = 'store', dest = 'generate_cl_f2'   , default = generate_cl_f2   , help = '', type=hdata.str2bool)
parser.add_argument('--generate_cl_f1f2' , action = 'store', dest = 'generate_cl_f1f2' , default = generate_cl_f1f2 , help = '', type=hdata.str2bool)
parser.add_argument('--generate_cl_f1f1' , action = 'store', dest = 'generate_cl_f1f1' , default = generate_cl_f1f1 , help = '', type=hdata.str2bool)
parser.add_argument('--generate_cl_f2f2' , action = 'store', dest = 'generate_cl_f2f2' , default = generate_cl_f2f2 , help = '', type=hdata.str2bool)
parser.add_argument('--pathout', action = 'store', dest = 'pathout', default = pathout, help = '')
parser.add_argument('--prefix' , action = 'store', dest = 'prefix' , default = prefix , help = '')
parser.add_argument('--suffix' , action = 'store', dest = 'suffix' , default = suffix , help = '')

#SHEARS
parser.add_argument('--path_to_shear_params_file', action = 'store', dest = 'path_to_shear_params_file', default = path_to_shear_params_file, help = '')
parser.add_argument('--survey_shear'             , action = 'store', dest = 'survey_shear'             , default = survey_shear             , help = '')
parser.add_argument('--dataset_shear'            , action = 'store', dest = 'dataset_shear'            , default = dataset_shear            , help = '')
parser.add_argument('--binning_shear'            , action = 'store', dest = 'binning_shear'            , default = binning_shear            , help = '', type=hdata.str2bool)
parser.add_argument('--parameters_shear_set'     , action = 'store', dest = 'parameters_shear_set'     , default = parameters_shear_set     , help = '')
parser.add_argument('--photometric_shear_lkl'    , action = 'store', dest = 'photometric_shear_lkl'    , default = photometric_shear_lkl    , help = '')
parser.add_argument('--bin_to_use_shear'         , action = 'store', dest = 'bin_to_use_shear'         , default = bin_to_use_shear         , help = '')
parser.add_argument('--include_ia'               , action = 'store', dest = 'include_ia'               , default = include_ia               , help = '', type=hdata.str2bool)
parser.add_argument('--L_model'                  , action = 'store', dest = 'L_model'                  , default = L_model                  , help = '')
parser.add_argument('--L_value'                  , action = 'store', dest = 'L_value'                  , default = L_value                  , help = '')
parser.add_argument('--F_model'                  , action = 'store', dest = 'F_model'                  , default = F_model                  , help = '')
parser.add_argument('--F_value'                  , action = 'store', dest = 'F_value'                  , default = F_value                  , help = '')
parser.add_argument('--path_to_L_file'           , action = 'store', dest = 'path_to_L_file'           , default = path_to_L_file           , help = '')
parser.add_argument('--path_to_F_file'           , action = 'store', dest = 'path_to_F_file'           , default = path_to_F_file           , help = '')
parser.add_argument('--beta_IA'                  , action = 'store', dest = 'beta_IA'                  , default = beta_IA                  , help = '')
parser.add_argument('--eta_IA'                   , action = 'store', dest = 'eta_IA'                   , default = eta_IA                   , help = '')
#parser.add_argument('--z_shear_min'     , action = 'store', dest = 'z_shear_min'     , default = z_shear_min    , help = '')
#parser.add_argument('--z_shear_max'     , action = 'store', dest = 'z_shear_max'     , default = z_shear_max    , help = '')
parser.add_argument('--nbins_shear'              , action = 'store', dest = 'nbins_shear'              , default = nbins_shear              , help = '')
parser.add_argument('--sigmaz_shear'             , action = 'store', dest = 'sigmaz_shear'             , default = sigmaz_shear             , help = '')
#parser.add_argument('--zbins_edges_shear'        , action = 'store', dest = 'zbins_edges_shear'        , default = zbins_edges_shear        , help = '')

#COUNT
parser.add_argument('--path_to_count_params_file', action = 'store', dest = 'path_to_count_params_file', default = path_to_count_params_file, help = '')
parser.add_argument('--survey_count'             , action = 'store', dest = 'survey_count'             , default = survey_count             , help = '')
parser.add_argument('--dataset_count'            , action = 'store', dest = 'dataset_count'            , default = dataset_count            , help = '')
parser.add_argument('--mode_count'               , action = 'store', dest = 'mode_count'               , default = mode_count               , help = '')
parser.add_argument('--bias_model'               , action = 'store', dest = 'bias_model'               , default = bias_model               , help = '')
parser.add_argument('--bias_value'               , action = 'store', dest = 'bias_value'               , default = bias_value               , help = '')
parser.add_argument('--path_to_bias_file'        , action = 'store', dest = 'path_to_bias_file'        , default = path_to_bias_file        , help = '')
parser.add_argument('--binning_count'            , action = 'store', dest = 'binning_count'            , default = binning_count            , help = '', type=hdata.str2bool)
parser.add_argument('--parameters_count_set'     , action = 'store', dest = 'parameters_count_set'     , default = parameters_count_set     , help = '')
parser.add_argument('--photometric_count_lkl'    , action = 'store', dest = 'photometric_count_lkl'    , default = photometric_count_lkl    , help = '')
parser.add_argument('--bin_to_use_count'         , action = 'store', dest = 'bin_to_use_count'         , default = bin_to_use_count         , help = 'all | 1,3 | 0to4 | 0to4,10 ("-" separates bins, "to" makes a range)')
parser.add_argument('--include_rsd_Gal'          , action = 'store', dest = 'include_rsd_Gal'          , default = include_rsd_Gal          , help = '', type=hdata.str2bool)
parser.add_argument('--include_mb_Gal'           , action = 'store', dest = 'include_mb_Gal'           , default = include_mb_Gal           , help = '', type=hdata.str2bool)
parser.add_argument('--mu_rsd'                   , action = 'store', dest = 'mu_rsd'                   , default = mu_rsd                   , help = '')
parser.add_argument('--slope_s_model'            , action = 'store', dest = 'slope_s_model'            , default = slope_s_model            , help = '')
parser.add_argument('--slope_s_value'            , action = 'store', dest = 'slope_s_value'            , default = slope_s_value            , help = '')
parser.add_argument('--path_to_slope_s_file'     , action = 'store', dest = 'path_to_slope_s_file'     , default = path_to_slope_s_file     , help = '')
parser.add_argument('--nbins_count'              , action = 'store', dest = 'nbins_count'              , default = nbins_count              , help = '')
parser.add_argument('--sigmaz_count'             , action = 'store', dest = 'sigmaz_count'             , default = sigmaz_count             , help = '')
#parser.add_argument('--zbins_edges_count'        , action = 'store', dest = 'zbins_edges_count'        , default = zbins_edges_count        , help = '')
#IM
parser.add_argument('--freq_min'          , action = 'store', dest = 'freq_min'          , default = freq_min          , help = '')
parser.add_argument('--freq_max'          , action = 'store', dest = 'freq_max'          , default = freq_max          , help = '')
parser.add_argument('--nchannels'         , action = 'store', dest = 'nchannels'         , default = nchannels         , help = '')
#parser.add_argument('--window_function_HI', action = 'store', dest = 'window_function_HI', default = window_function_HI, help = '')

#21cm
parser.add_argument('--omegaHI_model' , action = 'store', dest = 'omegaHI_model' , default = omegaHI_model , help = '')
parser.add_argument('--biasHI_model'  , action = 'store', dest = 'biasHI_model'  , default = biasHI_model  , help = '')
parser.add_argument('--fit_omegaHI'   , action = 'store', dest = 'fit_omegaHI'   , default = fit_omegaHI   , help = '', type=hdata.str2bool)
parser.add_argument('--fit_biasHI'    , action = 'store', dest = 'fit_biasHI'    , default = fit_biasHI    , help = '', type=hdata.str2bool)
parser.add_argument('--omegaHI'       , action = 'store', dest = 'omegaHI'       , default = omegaHI       , help = '')
parser.add_argument('--biasHI'        , action = 'store', dest = 'biasHI'        , default = biasHI        , help = '')
parser.add_argument('--include_rsd_HI', action = 'store', dest = 'include_rsd_HI', default = include_rsd_HI, help = '', type=hdata.str2bool)

#NonlIMBER
parser.add_argument('--l_limber_switch' , action = 'store', dest = 'l_limber_switch' , default = l_limber_switch , help = '')
parser.add_argument('--nz_field1'       , action = 'store', dest = 'nz_field1'       , default = nz_field1       , help = '')
parser.add_argument('--nz_field2'       , action = 'store', dest = 'nz_field2'       , default = nz_field2       , help = '')
parser.add_argument('--k_min'           , action = 'store', dest = 'k_min'           , default = k_min           , help = '')
parser.add_argument('--k_max'           , action = 'store', dest = 'k_max'           , default = k_max           , help = '')
parser.add_argument('--k_split'         , action = 'store', dest = 'k_split'         , default = k_split         , help = '')
parser.add_argument('--nk_log'          , action = 'store', dest = 'nk_log'          , default = nk_log          , help = '')
parser.add_argument('--npp_k'           , action = 'store', dest = 'npp_k'           , default = npp_k           , help = '')
parser.add_argument('--r_switch_tol'    , action = 'store', dest = 'r_switch_tol'    , default = r_switch_tol    , help = '')

arguments = parser.parse_args()
###############################################################################
# Variables
###############################################################################
#GENERAL
verbose   = bool( arguments.verbose  )
threshold = float(arguments.threshold)
#sphBessel = str(  arguments.sphBessel)
#COSMOLOGY
H0       = float(arguments.H0)
ombh2    = float(arguments.ombh2)
omch2    = float(arguments.omch2)
ns       = float(arguments.ns)
As       = float(arguments.As)
mnu      = float(arguments.mnu)
w0       = float(arguments.w0)
wa       = float(arguments.wa)
DE_model = str(  arguments.DE_model)
#CAMB
zmin_integration_camb   = float(arguments.zmin_integration_camb)
zmax_integration_camb   = float(arguments.zmax_integration_camb)
zsteps_integration_camb = int(arguments.zsteps_integration_camb)
kmax                    = float(arguments.kmax)
minkh                   = float(arguments.minkh)
maxkh                   = float(arguments.maxkh)
npoints                 = int(arguments.npoints)
Pk_nonlinear            = bool(arguments.Pk_nonlinear)
halofit_version         = str(arguments.halofit_version)
accuracyBoost           = float(arguments.accuracyBoost)
lsampleBoost            = float(arguments.lsampleBoost)
laccuracyBoost          = float(arguments.laccuracyBoost)
save_Pk                 = bool(arguments.save_Pk)
save_Pk_at_z            = np.asarray(arguments.save_Pk_at_z)

#load_Pk                 = bool(arguments.load_Pk)
#path_to_Pk              = str(arguments.path_to_Pk)
#path_to_hubble_z        = str(arguments.path_to_hubble_z)
#path_to_comovel_dist_z  = str(arguments.path_to_comovel_dist_z)

#APS
field_1          = str(arguments.field_1)
field_2          = str(arguments.field_2)
l_min            = float(arguments.l_min)
l_max            = float(arguments.l_max)
generate_cl_f1   = bool(arguments.generate_cl_f1)
generate_cl_f2   = bool(arguments.generate_cl_f2)
generate_cl_f1f2 = bool(arguments.generate_cl_f1f2)
generate_cl_f1f1 = bool(arguments.generate_cl_f1f1)
generate_cl_f2f2 = bool(arguments.generate_cl_f2f2)
pathout          = str(arguments.pathout)
prefix           = str(arguments.prefix)
suffix           = str(arguments.suffix)

#SHEAR
path_to_shear_params_file = str(arguments.path_to_shear_params_file)
survey_shear              = str(arguments.survey_shear)
dataset_shear             = str(arguments.dataset_shear)
binning_shear             = bool(arguments.binning_shear)
parameters_shear_set      = str(arguments.parameters_shear_set)
photometric_shear_lkl     = str(arguments.photometric_shear_lkl)
bin_to_use_shear          = int(arguments.bin_to_use_shear)
include_ia                = bool(arguments.include_ia)
L_model                   = str(arguments.L_model)
L_value                   = float(arguments.L_value)
path_to_L_file            = str(arguments.path_to_L_file)
F_model                   = str(arguments.F_model)
F_value                   = float(arguments.F_value)
path_to_F_file            = str(arguments.path_to_F_file)
beta_IA                   = float(arguments.beta_IA)
eta_IA                    = float(arguments.eta_IA)
#z_shear_min     = float(arguments.z_shear_min)
#z_shear_max     = float(arguments.z_shear_max)
nbins_shear               = int(  arguments.nbins_shear )
sigmaz_shear              = float(arguments.sigmaz_shear)
#zbins_edges_shear

#COUNT
path_to_count_params_file = str(arguments.path_to_count_params_file)
survey_count              = str(arguments.survey_count)
dataset_count             = str(arguments.dataset_count)
mode_count                = str(arguments.mode_count)
bias_model                = str(arguments.bias_model)
bias_value                = float(arguments.bias_value)
path_to_bias_file         = str(arguments.path_to_bias_file)
binning_count             = bool(arguments.binning_count)
parameters_count_set      = str(arguments.parameters_count_set)
photometric_count_lkl     = str(arguments.photometric_count_lkl)
bin_to_use_count          = str(arguments.bin_to_use_count)
include_rsd_Gal           = bool(arguments.include_rsd_Gal)
include_mb_Gal            = bool(arguments.include_mb_Gal)
mu_rsd                    = float(arguments.mu_rsd)
slope_s_model             = str(arguments.slope_s_model)
slope_s_value             = float(arguments.slope_s_value)
path_to_slope_s_file      = str(arguments.path_to_slope_s_file)
nbins_count               = int(arguments.nbins_count)
sigmaz_count              = float(arguments.sigmaz_count)
#zbins_edges_count =

#HI
freq_min  = float(arguments.freq_min)
freq_max  = float(arguments.freq_max)
nchannels = int(arguments.nchannels)

#21cm
omegaHI_model  = str(arguments.omegaHI_model)
biasHI_model   = str(arguments.biasHI_model)
fit_omegaHI    = bool(arguments.fit_omegaHI)
fit_biasHI     = bool(arguments.fit_biasHI)
omegaHI        = str(arguments.omegaHI)
biasHI         = str(arguments.biasHI)
include_rsd_HI = bool(arguments.include_rsd_HI)

#nonLIMBER
l_limber_switch = int(arguments.l_limber_switch)
nz_field1       = int(arguments.nz_field1)
nz_field2       = int(arguments.nz_field2)
k_min           = float(arguments.k_min)
k_max           = float(arguments.k_max)
k_split         = float(arguments.k_split)
nk_log          = int(arguments.nk_log)
npp_k           = int(arguments.npp_k)
r_switch_tol    = float(arguments.r_switch_tol)
############################################################################################
#####################################################################################################
if (generate_cl_f1==False) and (generate_cl_f1f1==True):
    generate_cl_f1=True
if (generate_cl_f2==False) and (generate_cl_f2f2==True):
    generate_cl_f2=True    

if omegaHI_model=="":
    omegaHI_model=None
if biasHI_model=="":
    biasHI_model=None
    
if omegaHI=="":
    omegaHI=None
if biasHI=="":
    biasHI=None
    
#if path_to_Pk=="":
#    path_to_Pk=None
#if path_to_hubble_z=="":
#    path_to_hubble_z=None    
#if path_to_comovel_dist_z=="":
#    path_to_comovel_dist_z=None        
    
if prefix=="":
    prefix=None
if suffix=="":
    suffix=None
    
if path_to_bias_file=="":
    path_to_bias_file=None
if path_to_slope_s_file=="":
    path_to_slope_s_file=None    
if slope_s_model=="":
    slope_s_model=None    
#    
if nbins_shear<=0:
    nbins_shear=None
else:
    nbins_shear=int(nbins_shear)    
if sigmaz_shear<=0:
    sigmaz_shear=None  
else:
    sigmaz_shear=float(sigmaz_shear)       
    
if nbins_count<=0:
    nbins_count=None
else:
    nbins_count=int(nbins_count)
if sigmaz_count<=0:
    sigmaz_count=None  
else:
    sigmaz_count=float(sigmaz_count)    
#print(suffix, type(suffix), len(suffix))
#####################################################################################################################################################################
#####################################################################################################################################################################
params_general = {'verbose'  : verbose,
                  'threshold': threshold,
                 # 'sphBessel': sphBessel
                 }
params = { 'H0'     : H0,
           'ombh2'  : ombh2,
           'omch2'  : omch2,
           'ns'     : ns,
           'As'     : As,
           'mnu'    : mnu,
           'w0'     : w0,
           'wa'     : wa,
           'DE_model': DE_model,
           'z'      : np.logspace(np.log10(zmin_integration_camb),np.log10(zmax_integration_camb), zsteps_integration_camb),
           'kmax'   : kmax,
           'minkh'  : minkh,
           'maxkh'  : maxkh,
           'npoints': npoints,
           'accuracyBoost'  : accuracyBoost,
           'lsampleBoost'   : lsampleBoost,
           'laccuracyBoost' : laccuracyBoost,
           'Pk_nonlinear'   : Pk_nonlinear,
           'halofit_version': halofit_version,
           'omegaHI_model'  : omegaHI_model,
           'biasHI_model'   : biasHI_model,
           'save_Pk'        : save_Pk,
           'save_Pk_at_z'   : save_Pk_at_z,
           #'load_Pk'               : load_Pk,
           #'path_to_Pk'            : path_to_Pk,
           #'path_to_hubble_z'      : path_to_hubble_z,
           #'path_to_comovel_dist_z': path_to_comovel_dist_z,
        }          

params_APS    = {'field_1'            : field_1, 
                 'field_2'            : field_2, 
                 'l_min'              : l_min, 
                 'l_max'              : l_max, 
                 'generate_cl_f1'     : generate_cl_f1, 
                 'generate_cl_f2'     : generate_cl_f2, 
                 'generate_cl_f1f2'   : generate_cl_f1f2, 
                 'generate_cl_f1f1'   : generate_cl_f1f1, 
                 'generate_cl_f2f2'   : generate_cl_f2f2,                  
                 'pathout'            : pathout, 
                 'prefix'             : prefix,
                 'suffix'             : suffix,
                 'include_rsd_HI'     : include_rsd_HI
                }

params_cmbwl_survey = {'field':'cmbwl'}

params_shear_survey = {'field':'shear', 'path_to_params_file':path_to_shear_params_file,
                       "survey":survey_shear, "dataset":dataset_shear, 'binning':binning_shear,
                       "parameters_set":parameters_shear_set, "photometric_lkl":photometric_shear_lkl, "bin_to_use":bin_to_use_shear,
                       "include_ia":include_ia,
                       'L_model':L_model, 'L_value':L_value, 'path_to_L_file':path_to_L_file,
                       'F_model':F_model, 'F_value':F_value, 'path_to_F_file':path_to_F_file,
                       'beta_IA':beta_IA, 'eta_IA':eta_IA,
                       #"z_min":z_shear_min, "z_max":z_shear_max, 
                       #'nbins':nbins_shear, 'sigmaz':sigmaz_shear,                        
                      }

params_count_survey = {'field':'density','path_to_params_file':path_to_count_params_file,
                       "survey":survey_count, "dataset":dataset_count, 'mode_count':mode_count,
                       'bias_model':bias_model, 'bias_value':bias_value,  'path_to_bias_file':path_to_bias_file,
                       'binning':binning_count,
                       "parameters_set":parameters_count_set, 
                       "photometric_lkl":photometric_count_lkl, "bin_to_use":bin_to_use_count,
                       "include_rsd_Gal":include_rsd_Gal, 'include_mb_Gal':include_mb_Gal,
                       'mu_rsd':mu_rsd, 
                       'slope_s_model':slope_s_model, 'slope_s_value':slope_s_value, 
                       'path_to_slope_s_file':path_to_slope_s_file,
                       #'nbins':nbins_count, 'sigmaz':sigmaz_count, 
                      }

params_hi_survey    = {'field':'hi',
                       "freq_min"     :freq_min,          "freq_max":freq_max,    "nchannels":   nchannels, 
                       'omegaHI_model':omegaHI_model, 'biasHI_model':biasHI_model, 
                       "fit_omegaHI"  :fit_omegaHI,     'fit_biasHI':fit_biasHI,
                       'omegaHI'      :omegaHI,             'biasHI':biasHI, 
                       }

params_APS['l'] = np.arange(params_APS['l_min'], params_APS['l_max']+1, 1)	
#binning=True
#####################################################################################################
del verbose, threshold, #sphBessel
del H0, ombh2, omch2, As, mnu, w0, wa, DE_model, ns, kmax, minkh, maxkh, npoints, Pk_nonlinear, halofit_version, save_Pk, save_Pk_at_z
del accuracyBoost, lsampleBoost, laccuracyBoost
del field_1, field_2, l_min, l_max, generate_cl_f1, generate_cl_f2, generate_cl_f1f2,generate_cl_f1f1, generate_cl_f2f2, pathout, prefix, suffix, 
del path_to_shear_params_file, survey_shear, dataset_shear, binning_shear, parameters_shear_set, photometric_shear_lkl, bin_to_use_shear, 
del include_ia, L_model, L_value, path_to_L_file, F_model, F_value, path_to_F_file, beta_IA, eta_IA, # nbins_shear,sigmaz_shear
del path_to_count_params_file, survey_count, dataset_count, binning_count, bias_model, bias_value, path_to_bias_file, parameters_count_set, 
del photometric_count_lkl, mode_count, #nbins_count,sigmaz_count
del include_rsd_Gal, include_mb_Gal, mu_rsd, slope_s_model, slope_s_value, path_to_slope_s_file
del freq_min, freq_max, nchannels, omegaHI_model, biasHI_model, fit_biasHI, fit_omegaHI, omegaHI, biasHI, include_rsd_HI
########################################################################################################################################
#### 3D MATTER POWER SPECTRUM from CAMB ################################################################################################
if params_general['verbose']:
    print('\n===========================================')
    print('Starting the code')
    print('===========================================\n')
    print('Calculating the matter Pk...')

pars = camb.set_params(halofit_version=params['halofit_version'],
                       w=params['w0'], wa=params['wa'], 
                       dark_energy_model=params['DE_model'],
                       H0=params['H0'], ombh2=params['ombh2'], 
                       omch2=params['omch2'], mnu=params['mnu'],                 
                      )#, HMCode_A_baryon=3.13, HMCode_eta_baryon=0.603, HMCode_logT_AGN=7.8)    

pars.set_accuracy(AccuracyBoost=params['accuracyBoost'], lSampleBoost=params['lsampleBoost'], lAccuracyBoost=params['laccuracyBoost'])
pars.InitPower.set_params(ns=params['ns'], As=params['As'])
pars.set_matter_power(redshifts=params['z'], kmax=params['kmax'], silent=True)
results   = camb.get_results(pars)
pk_interp = camb.get_matter_power_interpolator(pars, 
                                               nonlinear=params['Pk_nonlinear'], 
                                               hubble_units=False, k_hunit=False, 
                                               kmax=params['kmax'], 
                                               zmax=params['z'][-1])

results.z_input = params['z']
#####################################################################################################
####FIELD1
if params_general['verbose']:
    print('Calculating the LSS kernels for:')
    
if params_APS['field_1'].lower() == 'hi':
    params_APS['field_1_params'] = dcopy(params_hi_survey)
    params_APS['field_1_params'].update(hdata.nu_bins_vector(numin_ =params_APS['field_1_params']['freq_min'], 
                                        numax_ =params_APS['field_1_params']['freq_max'], 
                                        nbands_=params_APS['field_1_params']['nchannels'])
                                       )
    params_APS['field_1_params']['z'] = dcopy(np.flip(params_APS['field_1_params']['z'])) #<------- building F1 wth z-increasing
    #W_f1_func  = lambda x: cxft.kernel_hi(camb_params=pars, camb_results=results, 
    #                                 z=x, zrange=params_APS['field_1_params']['z'], 
    #                                 config_dict=params_APS['field_1_params'] , replace_inf2nan=True)
    W_f1_func = c4ft.kernel_hi_vec(
                #zout=zv, 
                camb_params=pars, 
                camb_results=results,
                zrange=params_APS['field_1_params']['z'], 
                replace_inf2nan=True, 
                use_input=False,
                config_dict=params_APS["field_1_params"], 
                params_interp=None, 
                get_interp_function=1
            ) 
    
    params_APS['field_1_params']['header'] = "[1] l, [>2] {}-{} Cl [multipoles, redshift/frequency bins]".format(params_APS['field_1'].upper(), params_APS['field_1'].upper())
    del params_APS['field_1_params']['min'], params_APS['field_1_params']['max']    
    if params_general['verbose']: print('Field 1: HI')
    del params_hi_survey
    #
else:
    raise NameError('field_1 must be hi, got {}'.format(params_APS['field_1'].lower()))
    
####FIELD2    
gal_bins = [] #initialize it        
if  params_APS['field_2'].lower() in ['cmbwl', 'wlcmb', 'convergence', 'cmb', 'kcmb', 'cmbk']:    
    params_APS['field_2_params'] = dcopy(params_cmbwl_survey)    
    params_APS['field_2_params']['z_min'] = 0
    params_APS['field_2_params']['z_max'] = cxft.chi_vec(results)['z_star']    
    #params_APS['field_2_params']['quad_bound']=[0.1,100]
    #params_APS['field_2_params']['np_ini']=500000
    W_f2_func  = cxft.kernel_cmb_interp(camb_params=pars, camb_results=results, interp=True) #lambda function
    params_APS['field_2_params']['header'] = "[1] l, [2] {f2}-{f2} Cl [multipoles, redshift/frequency bin] --survey: CMB".format(f2=params_APS['field_2'].upper())    
    gal_bins = [{'ibin'      : None, 'W': W_f2_func, # gal_bins name is only a ...
                 'params'    : params_APS['field_2_params'],
                 'z_support' : (params_APS['field_2_params']['z_min'], params_APS['field_2_params']['z_max']),
                 'header'    : params_APS['field_2_params']['header'],
                 'quad_bound'      : [0.1, 100], 'quad_limit'       : 5000,# CMBxCMB
                 'quad_bound_cross': None,       'quad_limit_cross': 100} # HIxCMB               
               ]
    if params_general['verbose']: print('Field 2: CMB WL')        
    del params_cmbwl_survey
    #
elif params_APS['field_2'].lower() in ['lensing','lens', 'shear']:       
    params_APS['field_2_params'] = dcopy(params_shear_survey)  
    params_APS['field_2_params'].update(cxft.load_survey_parameters(survey_name = params_APS['field_2_params']['survey'], 
                                        data_release= params_APS['field_2_params']['dataset'],
                                        type_field='lensing',
                                        path_file=params_APS['field_2_params']['path_to_params_file'])
                                       )   
    ## NEED TO CHECK
    if type(None)!=type(nbins_shear):
        params_APS['field_2_params']['nbins']=dcopy(nbins_shear)    
    if type(None)!=type(sigmaz_shear):
        if 'LSST' in params_APS['field_2_params']['survey'].upper():
            params_APS['field_2_params']['sigma_z']=dcopy(sigmaz_shear)
        elif 'EUCLID' in params_APS['field_2_params']['survey'].upper():
            params_APS['field_2_params']['sigma_b']=dcopy(sigmaz_shear)
            params_APS['field_2_params']['sigma_0']=dcopy(sigmaz_shear)
        else:
            pass        
        
    W_f2_j = cxft.kernel_galaxy_lensing_i_dict(ibin=params_APS['field_2_params']['bin_to_use'],
                                              camb_params=pars, camb_results=results, binning=params_shear_survey['binning'], 
                                              pars=params_APS['field_2_params'], verbose=0)
    #W_f2_func = lambda x: W_f2_j['W_interp'](x) #if (x>=params_APS['field_2_params']['z_min'])*(x<=params_APS['field_2_params']['z_max']) else 0    
    W_f2_func = W_f2_j['W_interp']
    params_APS['field_2_params']['header'] = "[1] l, [>2] {f1}-{f1} Cl [multipoles, redshift/frequency bin] --survey: {s} | --dataset: {d} | bin: {b}".format(f1=params_APS['field_2'].upper(),
                                                                                                                                                               s=params_APS['field_2_params']['survey'].upper(), 
                                                                                                                                                               d=params_APS['field_2_params']['dataset'].upper(),
                                                                                                                                                               b=params_APS['field_2_params']['bin_to_use']
                                                                                                                                                               )    
    #params_APS['field_2_params']['quad_bound']=None#[0.1,100]
    #params_APS['field_2_params']['np_ini']=500 
    gal_bins = [{'ibin'  : params_APS['field_2_params']['bin_to_use'], 'W': W_f2_func, 
                 'params': params_APS['field_2_params'],
                 'z_support' : (params_APS['field_2_params']['z_min'], params_APS['field_2_params']['z_max']),
                 'header'    : params_APS['field_2_params']['header'],                         
                 'quad_bound'      : None, 'quad_limit'      : 100,   # shear x shear
                 'quad_bound_cross': None, 'quad_limit_cross': 5000} # HIxshear
               ]        
    if params_general['verbose']: print('Field 2: SHEAR')        
    del params_shear_survey

elif params_APS['field_2'].lower() in ['galaxy', 'density', 'dens', 'source', 'overdensity', 'count', 'counting']:           
    params_APS['field_2_params'] = dcopy(params_count_survey)  
    params_APS['field_2_params'].update(cxft.load_survey_parameters(survey_name  = params_APS['field_2_params']['survey'], 
                                                                    data_release = params_APS['field_2_params']['dataset'], 
                                                                    type_field   = 'density',
                                                                    path_file    = params_APS['field_2_params']['path_to_params_file'])
                                       )      
    if type(None)!=type(nbins_count):
        params_APS['field_2_params']['nbins']=dcopy(nbins_count)
    if type(None)!=type(sigmaz_count):
        if 'LSST' in params_APS['field_2_params']['survey'].upper():
            params_APS['field_2_params']['sigma_z']=dcopy(sigmaz_count)
        elif 'EUCLID' in params_APS['field_2_params']['survey'].upper():
            params_APS['field_2_params']['sigma_b']=dcopy(sigmaz_count)
            params_APS['field_2_params']['sigma_0']=dcopy(sigmaz_count)
        else:
            pass 
    f2name     = params_APS['field_2'].upper()           
    nbins      = params_APS['field_2_params']['nbins']
    bins_count = hdata.parse_bins(params_APS['field_2_params']['bin_to_use'], nbins)
    if not bins_count or any(b < 0 or b >= nbins for b in bins_count):
        raise ValueError('bin_to_use_count {} outside [0, {})'.format(bins_count, nbins))
    params_APS['field_2_params']['bins_to_use'] = bins_count
    edges_g   = cnlb.galaxy_bin_edges(params_APS['field_2_params'])
    gal_bins  = [cnlb.build_count_bin(b, params_APS['field_2_params'], pars, results, f2name, edges_g) for b in bins_count]
         
    params_APS['field_2_params']['header'] = ("[1] l, [>2] {f1}-{f1} Cl [multipoles, redshift/frequency bin] "
                                              "--survey: {s} | --dataset: {d} | bin: {b}").format(f1=params_APS['field_2'].upper(),
                                                                                                  s=params_APS['field_2_params']['survey'].upper(),
                                                                                                  d=params_APS['field_2_params']['dataset'].upper(),
                                                                                                  b=params_APS['field_2_params']['bin_to_use']
                                                                                                  ) 
    
    if params_general['verbose']: print('Field 2: COUNT')
    del params_count_survey
else:
    raise NameError('No Field named {}'.format( params_APS['field_2']))   

params_APS['prefix_raw'] = params_APS['prefix']
params_APS['prefix']     = params_APS['prefix'].replace('{b}', 'all') if params_APS['prefix'] else None
if len(gal_bins)>1 and (params_APS['prefix_raw'] is None or '{b}' not in params_APS['prefix_raw']):
    params_APS['prefix_raw'] = (params_APS['prefix_raw'] + '_' if params_APS['prefix_raw'] else '') + 'bin{b}'
    if params_general['verbose']:
        print('prefix has no {b}; using', params_APS['prefix_raw'])
#####################################################################################################
# nonLIMBER: [lmin,lswitch]
#    LIMBER: [lswitch+1,lmax]
ells = np.asarray(params_APS['l'], dtype=int)
if l_limber_switch<0:
    mask_nl = np.ones(ells.size, dtype=bool)#all accepts
else:
    mask_nl = ells<l_limber_switch #only ells<l_limber_switch are true. (nonlimber regime)
#'~' is a logical NOT (bitwise inversion).  when it is applied to a bool array, it flips true->false and false->true
mask_lim = ~mask_nl  
idx_nl   = np.where(mask_nl)[0]
ells_lim = ells[mask_lim] #ells in limber regime
z_edges  = params_APS['field_1_params']['z']
nch      = z_edges.size - 1

#want_blocks = params_APS['generate_cl_f1f1'] or params_APS['generate_cl_f2f2']
#if want_blocks and l_limber_switch >= 0:
#    raise ValueError('{f1}x{f1}/{f2}x{f2} blocks are still only implemented fully non-Limber. '
#                     'Set l_limber_switch = -1.'.format(f1=params_APS['field_1'].upper(),
#                                                        f2=params_APS['field_2'].upper())
#                    )
is_f2_count = params_APS['field_2'].lower() in ['galaxy', 'density', 'dens', 'source', 'overdensity', 'count', 'counting']
if params_APS['generate_cl_f2f2'] and not is_f2_count:
    raise ValueError('generate_cl_f2f2 only applies to field_2 = count')
    
#Pre-allocate arrays
nbgal = len(gal_bins)
Cl_f1   = np.zeros((nch,          ells.size), dtype=float) if params_APS['generate_cl_f1'  ] else None
Cl_f2   = np.zeros((nbgal,        ells.size), dtype=float) if params_APS['generate_cl_f2'  ] else None
Cl_f1f2 = np.zeros((nbgal, nch  , ells.size), dtype=float) if params_APS['generate_cl_f1f2'] else None
Cl_f1f1 = np.zeros((nch  , nch  , ells.size), dtype=float) if params_APS['generate_cl_f1f1'] else None
Cl_f2f2 = np.zeros((nbgal, nbgal, ells.size), dtype=float) if params_APS['generate_cl_f2f2'] else None
#####################################################################################################
need_hi = params_APS['generate_cl_f1'] or params_APS['generate_cl_f1f2'] or params_APS['generate_cl_f1f1']
need_g  = params_APS['generate_cl_f2'] or params_APS['generate_cl_f1f2'] or params_APS['generate_cl_f2f2']
#####################################################################################################
rsd_hi_requested  = need_hi and params_APS['include_rsd_HI']
rsd_gal_requested = need_g and is_f2_count and params_APS['field_2_params'].get('include_rsd_Gal', False)
if ells_lim.size>0 and (rsd_hi_requested or rsd_gal_requested):
    raise ValueError('RSD is currently implemented only in the non-Limber branch. '
                     'Set l_limber_switch = -1, or disable RSD.')
#####################################################################################################
r_at_switch = {}   #filled at the Limber switch; stays empty when there is no switch
if idx_nl.size > 0 and (need_hi or need_g):#non-limber regime
    t_nl = time.time()
    ###
    zmax_all = max([z_edges[-1]] + [g['z_support'][1] for g in gal_bins]) #zmax between HI and Gal
    #k_grid covering both Field 1 and Field 2    
    chi_max  = results.comoving_radial_distance(zmax_all)    
    k_grid  = cnlb.build_hybrid_k_grid(chi_max=chi_max, 
                                       k_min=k_min, k_split=k_split,
                                       k_max=k_max, nklog=nk_log, npp=npp_k)
    
    use_rsd_hi  = params_APS['include_rsd_HI']
    use_rsd_gal = is_f2_count and params_APS['field_2_params'].get('include_rsd_Gal', False)
    need_rsd    = use_rsd_hi or use_rsd_gal
    f_interp    = cxft.get_growth_rate_interp(pars, results) if need_rsd else None        
    
    #[FIELD1] precomputing HI tracer (field1)
    hi_tracers = []
    for i in range(nch):
        z_a, z_b       = z_edges[i], z_edges[i+1]
        z_nodes, wz    = cnlb.gauss_legendre_z_grid(z_a, z_b, nz_field1) #z_nodes and weights w(z) for integral over [za,zb]
        W_overd, W_rsd = cnlb.kernel_hi_nodes( z_nodes=z_nodes, z_min=z_a, z_max=z_b,
                                               camb_params=pars, camb_results=results,
                                               config_dict=params_APS['field_1_params'],
                                               include_rsd_HI = params_APS['include_rsd_HI'],
                                               f_interp=f_interp,
                                              )
        hi_tracers.append(cnlb.make_tracer(z_nodes, wz, W_overd, W_rsd, results, pk_interp, k_grid))

    #[FIELD2] precompute Field2 (galaxy bin) tracer on the same kgrid
    gal_tracers = []
    for g in gal_bins:
        zg_a, zg_b   = g['z_support']
        zg_nodes, wg = cnlb.gauss_legendre_z_grid(zg_a, zg_b, nz_field2)
        if is_f2_count:
            Wg_overd, Wg_rsd = cnlb.kernel_galaxy_nodes(z_nodes=zg_nodes, 
                                                        W_overd_func=g['W'],
                                                        config_dict=g['params'],
                                                        camb_params=pars, 
                                                        camb_results=results,
                                                        include_rsd=use_rsd_gal, 
                                                        f_interp=f_interp)
        else:
            Wg_overd, Wg_rsd = np.nan_to_num(g['W'](zg_nodes), nan=0.0), None
        gal_tracers.append(cnlb.make_tracer(zg_nodes, wg, Wg_overd, Wg_rsd, results, pk_interp, k_grid))    
    ###
    if params_general['verbose']:
        print('Computing non-Limber Cls for {} multipoles (l = {}..{})...'.format(idx_nl.size, 
                                                                                  ells[idx_nl[0]], 
                                                                                  ells[idx_nl[-1]]
                                                                                 ))

    for count, idx in enumerate(idx_nl):
        ell      = ells[idx]
        jl_table = cnlb.build_jl_table(ell, x_max=k_grid[-1]*chi_max, dx=0.02, include_rsd=need_rsd)
        D_hi     = np.array([cnlb.compute_delta_ell(ell, k_grid, *t, jl_table) for t in hi_tracers])  if need_hi else None
        D_g      = np.array([cnlb.compute_delta_ell(ell, k_grid, *t, jl_table) for t in gal_tracers]) if need_g  else None
        if params_APS['generate_cl_f1f1']:     
            Cl_f1f1[:,:,idx] = cnlb.cl_block(k_grid, D_hi, D_hi) # (nch, nch, nell)
        elif params_APS['generate_cl_f1']:#Ps.: Cl_f1 = np.einsum('iil->il', Cl_hihi) [diagonal term]
            Cl_f1[:,idx]     = [cnlb.cl_from_deltas(k_grid, d, d) for d in D_hi]
        if params_APS['generate_cl_f2f2']:    
            Cl_f2f2[:,:,idx] = cnlb.cl_block(k_grid, D_g, D_g)   # (nbgal, nbgal, nell)
        elif params_APS['generate_cl_f2']:    
            Cl_f2[:,idx]     = [cnlb.cl_from_deltas(k_grid, d, d) for d in D_g]
        if params_APS['generate_cl_f1f2']:  
            Cl_f1f2[:,:,idx] = cnlb.cl_block(k_grid, D_g, D_hi)  # (nbgal, nch, nell)

        if params_general['verbose'] and ((count+1)%25==0 or count==idx_nl.size-1):
            print('  non-Limber progress: {}/{} (l={}) [{:.1f}s]'.format(count+1,idx_nl.size,ell,time.time()-t_nl))
    #If it is assumed the full f1 matrix, clf1f1, we fill clf1 as its diag.
    if (Cl_f1f1 is not None) and (Cl_f1 is not None): Cl_f1[:] = np.einsum('iil->il', Cl_f1f1)
    if (Cl_f2f2 is not None) and (Cl_f2 is not None): Cl_f2[:] = np.einsum('aal->al', Cl_f2f2)

    if ells_lim.size > 0:#Check the jump of the off-diagonal terms at the Limber switch
        idx_last = idx_nl[-1]
        checks   = [] #checks = {[field_name, cl[last nonLimber], division name]}
        if Cl_f1f1 is not None:
            checks.append((params_APS['field_1'].upper(), Cl_f1f1[:,:,idx_last], 'channels'))
        if Cl_f2f2 is not None and nbgal > 1:
            checks.append((params_APS['field_2'].upper(), Cl_f2f2[:,:,idx_last], 'bins'    ))
        for name, C, unit in checks:
            rmax, i = cnlb.max_neighbour_corr(C)
            r_at_switch[name] = rmax
            msg = ('{n}x{n}: max |r(i,i+1)| = {r:.3f} ({u} {i},{j}) at l = {l}, the last non-Limber multipole. '
                   'Above l_limber_switch = {s} these off-diagonals are Limber (~0 for {n}).').format(
                   n=name, r=rmax, u=unit, i=i, j=i+1, l=ells[idx_last], s=l_limber_switch)
            if rmax>r_switch_tol:
                print('WARNING: '+msg+' Exceeds r_switch_tol = {}: raise l_limber_switch or use -1.'.format(r_switch_tol))
            elif params_general['verbose']:
                print(msg)        

#####################################################################################################
if params_general['verbose']:
    print('\n------------------------------------------')
    print('Starting to produce Angular Power Spectrum')
    print('------------------------------------------\n')

if params['save_Pk']:
    if params_general['verbose']: print('Generating Matter Power Spectrum (Pk)...')
    ksave = np.logspace(np.log10(1e-5), np.log10(params['kmax']), 200)
    zsave = params['save_Pk_at_z']
    zstring = np.array2string(zsave, precision=4, separator=', ')
    if params_general['verbose']: print('Matter Pk at z: {}\n'.format(zstring))
    #np.array2string(zsave, precision=4, separator=', ')
    Pksave = []
    for i,iz in enumerate(zsave):
        Pksave.append(pk_interp.P(iz,ksave))
    Pksave = np.asarray( Pksave )

    _ = cxft.savedata_pk(k_ = ksave, 
                         Pk_= np.asmatrix(Pksave), 
                   filename = 'matterPk', 
                     prefix = params_APS['prefix'], 
                     suffix = params_APS['suffix'], 
                     path   = params_APS['pathout'],                                  
                     header =  "[1] k [1/Mpc], [>2] Pk (k,z) [Mpc3], z:{} ".format(zstring)
                        )        
    del zstring, zsave, ksave, Pksave

#####################################################################################################
# Galaxy bin edges for the Limber tails (computed once, shared by the COUNT and HIxCOUNT tails)
    
if params_APS['generate_cl_f1']:
    # Mandatory f1=HI -- the same estructure can be use to gamma
    if params_general['verbose']: print('Generating {} Ang Power Spectrum...'.format(params_APS['field_1'].upper()))        
    if ells_lim.size > 0: # The binning is constructed in redshift sorting
        if params_general['verbose']:
            print('Computing high-l Limber tail for {} (l = {}..{})...'.format(params_APS['field_1'].upper(), ells_lim[0], ells_lim[-1]))
        for i in range(nch):
            Cl_f1[i, mask_lim] = np.atleast_1d(
                cxft.angular_power_spectrum_ij(
                    camb_params=pars,
                    camb_results=results,
                    Pk_camb_interp=pk_interp,
                    params_aps=params_APS,
                    W_f1_i=W_f1_func,
                    W_f2_j=W_f1_func,
                    l=ells_lim,
                    z_min=z_edges[i],
                    z_max=z_edges[i+1],
                    kind_integrator='quad',
                    quad_limit=100,
                    verbose=False,
                )['cl']
            )
    
    ind = np.where((Cl_f1<params_general['threshold'])*(Cl_f1>-params_general['threshold']))
    Cl_f1[ind]=0    
    ###
    if params_general['verbose']: print('Generated.\nSaving...')
    import creating_dir
    creating_dir.verification_dir(params_APS['pathout'].split('/')[-1], "/".join(( params_APS['pathout'].split('/')[:-1] )))
    #creating_dir.verification_dir("auxiliary_data",params_APS['pathout'])
    pathname = cxft.savedata(l_ = params_APS['l'], 
                             Cl_= np.asmatrix(Cl_f1), filename='{}_cl'.format(params_APS['field_1'].upper()), 
                             prefix = params_APS['prefix'] , suffix=params_APS['suffix'], 
                             path   = params_APS['pathout'], header=params_APS['field_1_params']['header'])        
    if params_general['verbose']: print('Saved at {}'.format(pathname))
    print('\n')
else:
    if params_general['verbose']: print('skipping {} Ang Power Spectrum'.format(params_APS['field_1'].upper()))
    print('\n')
        
if params_APS['generate_cl_f2']:
    if params_general['verbose']: print('Generating {} Ang Power Spectrum...'.format(params_APS['field_2'].upper()))
    if ells_lim.size > 0:    
        for ib, g in enumerate(gal_bins):
            Cl_f2[ib, mask_lim] = np.atleast_1d(cxft.angular_power_spectrum_ij(
                                      camb_params=pars, camb_results=results, 
                                      Pk_camb_interp=pk_interp, params_aps=params_APS,
                                      W_f1_i=g['W'], W_f2_j=g['W'], l=ells_lim,
                                      z_min=params_APS['field_2_params']['z_min'], 
                                      z_max=params_APS['field_2_params']['z_max'],
                                      kind_integrator='quad', 
                                      quad_limit=g['quad_limit'], quad_bound=g['quad_bound'],
                                      verbose=False)['cl'])
    ###
    ind = np.where((Cl_f2<params_general['threshold'])*(Cl_f2>-params_general['threshold']))
    Cl_f2[ind]=0    
    ###
    if params_general['verbose']: print('Generated.\nSaving...')
    import creating_dir
    creating_dir.verification_dir(params_APS['pathout'].split('/')[-1], "/".join(( params_APS['pathout'].split('/')[:-1] )))
    for ib, g in enumerate(gal_bins):
        bin_tag  = g['ibin'] if g['ibin'] is not None else 'all'
        prefix = params_APS['prefix_raw'].format(b=bin_tag) if params_APS['prefix_raw'] else None
        pathname = cxft.savedata(l_ = params_APS['l'], 
                                 Cl_= np.asmatrix(Cl_f2[ib]), filename='{}_cl'.format(params_APS['field_2'].upper()), 
                                 prefix = prefix, suffix=params_APS['suffix'], 
                                 path   = params_APS['pathout'], header=g['header']
                                )        
        if params_general['verbose']: print('Saved at {}'.format(pathname))
    print('\n') 
else:
    if params_general['verbose']: print('skipping {} Ang Power Spectrum'.format(params_APS['field_2'].upper()))


#####################################################################################################
import creating_dir
creating_dir.verification_dir(params_APS['pathout'].split('/')[-1], 
                              "/".join(params_APS['pathout'].split('/')[:-1]))
f1p, f2p     = params_APS['field_1_params'] , params_APS['field_2_params']
F1, F2       = params_APS['field_1'].upper(), params_APS['field_2'].upper()
common_attrs = cnlb.hdf5_safe_attrs({'l_limber_switch': l_limber_switch,
                                     'nz_field1': nz_field1, 'nz_field2': nz_field2,
                                     'k_min': k_min, 'k_split': k_split, 'k_max': k_max, 
                                     'npp_k': npp_k, 'nk_log': nk_log,
                                     'include_rsd_HI' : params_APS['include_rsd_HI'],
                                     'include_rsd_Gal': f2p.get('include_rsd_Gal', False),
                                     'survey': f2p.get('survey'), 'dataset': f2p.get('dataset'),
                                     'nbins' : f2p.get('nbins'),  'sigma_z': f2p.get('sigma_z'),
                                     'omegaHI_model': f1p['omegaHI_model'], 'biasHI_model': f1p['biasHI_model'],
                                     'H0': params['H0'], 'ombh2': params['ombh2'], 'omch2': params['omch2'],
                                     'As': params['As'], 'ns': params['ns'], 'Pk_nonlinear': params['Pk_nonlinear']})
del f1p,f2p,F1,F2
#####################################################################################################
if params_APS['generate_cl_f1f1']:
    if ells_lim.size>0: #Limber tail
        Cl_f1f1[:,:,mask_lim]=0.0
        if Cl_f1 is not None:
            for i in range(nch):
                Cl_f1f1[i,i,mask_lim] = Cl_f1[i,mask_lim]
    pathname = cnlb.hdf5_pathname(pathname = params_APS['pathout'], 
                                  filename = '{f}x{f}_cl'.format(f=params_APS['field_1'].upper()),
                                  prefix   = params_APS['prefix'], 
                                  suffix   = params_APS['suffix'])
    cnlb.save_block_hdf5(pathname, Cl_f1f1, ells, symmetric=True,
                         datasets  = {'z_edges': z_edges, 'nu_edges': np.flip(params_APS['field_1_params']['nu'])},
                         attrs     = dict(common_attrs, 
                                          axes='ch_i, ch_j, ell',
                                          r_neighbour_at_switch=r_at_switch.get(params_APS['field_1'].upper(), -1.0)),
                         threshold = params_general['threshold'])
    if params_general['verbose']: print('Saved at {}'.format(pathname))
    
if params_APS['generate_cl_f2f2']:
    if ells_lim.size>0:
        for bin_a in range(nbgal):
            if Cl_f2 is not None:
                Cl_f2f2[bin_a,bin_a,mask_lim] = Cl_f2[bin_a, mask_lim]  # same diagonal as COUNT files
            for bin_b in range(bin_a+1 if Cl_f2 is not None else bin_a, nbgal):
                (za0, za1) = gal_bins[bin_a]['z_support']
                (zb0, zb1) = gal_bins[bin_b]['z_support']
                z0         = max(za0, zb0)
                z1         = min(za1, zb1)
                cl = 0.0 if z0 >= z1 else np.atleast_1d(cxft.angular_power_spectrum_ij(
                                                             camb_params  = pars, 
                                                             camb_results = results, 
                                                             Pk_camb_interp = pk_interp, 
                                                             params_aps     = params_APS,
                                                             W_f1_i = gal_bins[bin_a]['W'],
                                                             W_f2_j = gal_bins[bin_b]['W'], 
                                                             l      = ells_lim,
                                                             z_min  = z0, 
                                                             z_max  = z1, 
                                                             kind_integrator='quad', 
                                                             quad_limit=5000,
                                                             quad_bound=None, verbose=False)['cl'])
                Cl_f2f2[bin_a,bin_b,mask_lim]=cl
                Cl_f2f2[bin_b,bin_a,mask_lim]=cl
    bin_tag  = [g['ibin'] for g in gal_bins]
    bin_tag  = cnlb.bins_tag(bin_tag)
    pathname = cnlb.hdf5_pathname(pathname=params_APS['pathout'],
                                  filename='{f}x{f}_cl'.format(f=params_APS['field_2'].upper()),
                                  prefix=params_APS['prefix_raw'].format(b=bin_tag) if params_APS['prefix_raw'] else bin_tag,
                                  suffix=params_APS['suffix']
                                 )
    cnlb.save_block_hdf5(pathname, Cl_f2f2, ells, symmetric=True,
                         datasets={'bins'     : np.array([g['ibin'     ] for g in gal_bins]),
                                   'z_support': np.array([g['z_support'] for g in gal_bins])},
                         attrs     = dict(common_attrs, 
                                          axes='bin_a, bin_b, ell', 
                                          r_neighbour_at_switch=r_at_switch.get(params_APS['field_2'].upper(), -1.0)),
                         threshold = params_general['threshold'])
    
    if params_general['verbose']: print('Saved at {}'.format(pathname))        
#####################################################################################################
if params_APS['generate_cl_f1f2']:
    if params_general['verbose']: print('Generating {}x{} Ang Power Spectrum...'.format(params_APS['field_1'].upper(), params_APS['field_2'].upper()))
    if ells_lim.size > 0:
        for ib, g in enumerate(gal_bins):
            for i in range(nch):
                zxmin = max(z_edges[i]  , params_APS['field_2_params']['z_min'])
                zxmax = min(z_edges[i+1], params_APS['field_2_params']['z_max'])
                if zxmin <= zxmax:
                    Cl_f1f2[ib, i, mask_lim] = np.atleast_1d(cxft.angular_power_spectrum_ij(
                                                             camb_params=pars, camb_results=results, 
                                                             Pk_camb_interp=pk_interp, params_aps=params_APS,    
                                                             W_f1_i=W_f1_func, W_f2_j=g['W'], l=ells_lim,
                                                             z_min=zxmin, z_max=zxmax,
                                                             kind_integrator='quad', 
                                                             #any entry missing the new keys falls back to the auto settings
                                                             quad_limit=g.get('quad_limit_cross', g['quad_limit']),
                                                             quad_bound=g.get('quad_bound_cross', g['quad_bound']),
                                                             verbose=False)['cl'])
                else:
                    Cl_f1f2[ib, i, mask_lim] = 0.0   
    ind = np.where((Cl_f1f2<params_general['threshold'])*(Cl_f1f2>-params_general['threshold']))
    Cl_f1f2[ind]=0 
    ###
    if params_general['verbose']: print('Generated.\nSaving...')
    import creating_dir
    creating_dir.verification_dir(params_APS['pathout'].split('/')[-1], "/".join(( params_APS['pathout'].split('/')[:-1] )))
    #creating_dir.verification_dir("auxiliary_data",params_APS['pathout'])
    for ib, g in enumerate(gal_bins):
        bin_tag  = g['ibin'] if g['ibin'] is not None else 'all'
        prefix = params_APS['prefix_raw'].format(b=bin_tag) if params_APS['prefix_raw'] else None
        pathname = cxft.savedata(l_ = params_APS['l'], 
                                 Cl_= np.asmatrix(Cl_f1f2[ib]), filename='{}x{}_cl'.format(params_APS['field_1'].upper(), params_APS['field_2'].upper()), 
                                 prefix = prefix, suffix=params_APS['suffix'], 
                                 path   = params_APS['pathout'], 
                                 header =  "[1] l, [>2] {}-{} Cl [multipoles, redshift/frequency bins]".format(params_APS['field_1'].upper(), params_APS['field_2'].upper())
                                )      
        if params_general['verbose']: print('Saved at {}'.format(pathname))
    print('\n')
else:
    if params_general['verbose']:  print('skipping {}x{} Ang Power Spectrum...'.format(params_APS['field_1'].upper(), params_APS['field_2'].upper()))
if params_general['verbose']:
    print('------------------------------------------')
    print('END: {0:.2f} seg'.format(time.time()-timei))
    print('------------------------------------------\n')