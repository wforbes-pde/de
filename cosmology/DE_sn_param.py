import pandas as pd
import itertools
import os
import sys
from datetime import datetime
import logging
import numpy as np
import matplotlib
#matplotlib.use('Agg')
import matplotlib.pyplot as plt
from DE_sn_helper import DEModelClass, MCMCClass # SupernovaDataClass
from DE_matrix_sn import differential_evolution
from DE_sn_helper import post_DE, post_DE_MCMC, return_refine_count, custom_run, reduce_redshift
from pandas_ods_reader import read_ods
import random

print_master = True


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    #logging.basicConfig(level=logging.CRITICAL, format='%(asctime)s %(levelname)s %(message)s')
    dir_path = os.path.dirname(os.path.realpath(__file__))
    start = datetime.now()

    # DE parameter exploration ibus restart

    title = 'supernova-test'
    DE_grid = {'G':[ 10000 ], # 
            'NP':[ 64 ] , # 
            'F':[ 0.05 ], # 0.2
            'CR': [ 0.7 ], # 0.7
            'mutation_type': [ 'random', ], # random
            'NPI': [ 4 ], #    
            'track_len': [ 2 ], # min 2 
            'init': [ ('uniform',None,None),
                    ], 
            'refine_param': [ # (5,5,20,False), 
                              (5,5,20,True), 
                                ], # refine_gen_start, refine_current_start, refine_mod_start, refine_random
                            # return_combo_list(ffs, 2),
            'F_refine': [ 'default' ], # 'gen_variable', 'index_variable', 'dim_variable', 'general', 'default'
            'F_delta': [ 0.01 ], # 0.01
            'lowerF': [ 0.05,], # 0.1
            'upperF': [ 0.2, ], # 0.9
            'mutation_refine': [ 'default',], # 'default', 'variable', 'weight_variable',
            'CR_refine': [ 'default' ], # 'default', 'variable', 'weight_variable', 
            'CR_delta': [ 0.1 ], # 
            'lowerCR': [ 0.5 ], # 0.1
            'upperCR': [ 0.9 ], # 0.9
            'return_method': [ 'standard', ], 
            'mcmc_args': [ # (False, False, None), # no MCMC
                           # (True, True, 6), # mcmc multiple chain
                           # (True, True, 12), # mcmc multiple chain
                            (True, True, 32), # mcmc multiple chain
                          #  (True, False, 1) # mcmc single chain
                         ], # run_mcmc, run_multiple
            'burn_in': [ 5000 ], # 12000
            'error_dist': [ 'norm', ], # norm, unif 
            'error_std': [ 1e-4 ], # 1e-4,
            'error_metric': [ 'chisq' ] , # 'rmse', 'mape', 'mae',
            'run_enh':  [ # run_svd, run_cluster, run_local
                                (False, False, False),
                             # (True, True, True),
                            ],
                          # return_combo_list([True, False], 3),
            'pred_post_sample': [ 'default', ], # 5000
            'obs_data': [    'supernova+chronometer', 'supernova+chronometer+bao', 'supernova+chronometer+bao+cmb'
                        # 'supernova+chronometer', 'supernova+chronometer+bao', 'supernova+chronometer+bao+cmb'
                                 ], # 
            'seed': [ None, ], # None for random, int
            'experiment': [ 'inclusion' ], # 'inclusion', 'exclusion'
            'physical': [ (299792.458, 8.4e-5, 144.43, 0.0104110, 0.0000031, 1089.92 ) ] ,
                        # c = 299792.458 km/s, Omega_r = 8.4e-5, rs = 144.43 Mpc, theta_star = 0.0104110, theta_star_sigma = 0.0000031, z_star = 1089.92
            'model': [ 'DDE', 'CDM' ], # 'DDE', 'CDM'
            'penalty': [ (1, 1), ], 
    }
    
    a = DE_grid.values()
    combinations = list(itertools.product(*a))
    
    # observational supernova data

    n_bins = 240
    z_tilde, mu_tilde, L = reduce_redshift(n_bins)    
    
    # observational uncorrelated isotropic BAO data ?

    obs_data_path = r'../data/obs-data.ods'
    bao = read_ods(obs_data_path, sheet='uncorr_bao')
    logging.info(f'loading worksheet bao data {obs_data_path}')
    uncorr_bao = bao[bao['Use'] == True]
    columns = ['z', 'Value', 'Parameter', 'Error']
    uncorr_bao = uncorr_bao[columns]
    uncorr_bao = uncorr_bao.reset_index(drop=True)
    uncorr_bao_error = uncorr_bao['Error']

    # need indices for
    # rd/DV, DA/rd/ DV/rd, DH/rd, Htrs
    # table has DH cdo

    rso_DV_indices = uncorr_bao[uncorr_bao['Parameter'] == 'rd/DV'].index
    DA_ors_indices = uncorr_bao[uncorr_bao['Parameter'] == 'DA/rd'].index
    DV_ors_indices = uncorr_bao[uncorr_bao['Parameter'] == 'DV/rd'].index
    DH_ors_indices = uncorr_bao[uncorr_bao['Parameter'] == 'DH/rd'].index
    H_trs_indices = uncorr_bao[uncorr_bao['Parameter'] == 'Htimesrd'].index

    uncorr_bao_indices = rso_DV_indices, DA_ors_indices, DV_ors_indices, DH_ors_indices, H_trs_indices

    # observational correlated anisotropic BAO data ?
    # need indices for
    # DV/rs, DM/rs, DH/rs

    obs_data_path = r'../data/obs-data.ods'
    corr_aniso_bao = read_ods(obs_data_path, sheet='corr_aniso_bao')
    logging.info(f'loading worksheet corr bao data {obs_data_path}')
    columns = ['zHD', 'value at z', 'quantity']
    corr_aniso_bao = corr_aniso_bao[columns]

    DV_ors_indices = corr_aniso_bao[corr_aniso_bao['quantity'] == 'DV_over_rs'].index
    DM_ors_indices = corr_aniso_bao[corr_aniso_bao['quantity'] == 'DM_over_rs'].index
    DH_ors_indices = corr_aniso_bao[corr_aniso_bao['quantity'] == 'DH_over_rs'].index

    aniso_bao_indices = DV_ors_indices, DM_ors_indices, DH_ors_indices

    file_path = r'../data/desi_gaussian_bao_ALL_GCcomb_cov.txt'
    logging.info(f'loading corr bao cov data {file_path}')
    aniso_bao_cov = pd.read_csv(file_path, sep=r'\s+', engine='python', header=None)

    # add chronometer below

    # Runs 0-2 DDE with low z
    # Runs 100-102 DDE without low z

    # Runs 300-302 non-flat lambda CDM with low z
    # Runs 400-402 non-flat lambda CDM without low z

    #######

    models = []
    master = []
    diag_list = []
    run = 0
    for param in combinations:
        if True:
        #try:           

            G = param[0] # max number of generations
            NP = param[1] # number of parameter vectors in each generation         
            F = param[2] # mutate scaling factor
            CR = param[3] # crossover rate 
            mutation_type = param[4]
            NPI = param[5]
            track_length = param[6]
            init = param[7]
            refine_param = param[8]
            F_refine = param[9]
            F_delta = param[10]
            lowerF = param[11]
            upperF = param[12]
            mutation_refine = param[13]
            CR_refine = param[14]
            CR_delta = param[15]
            lowerCR = param[16]
            upperCR = param[17]
            return_method = param[18]                
            mcmc_args = param[19]
            burn_in = param[20]
            error_dist = param[21]
            error_std = param[22]                
            error_metric = param[23]          
            run_enh = param[24]       
            pred_post_sample = param[25]
            obs_data_ = param[26]
            seed_ = param[27]
            experiment_ = param[28]
            physical_ = param[29]
            model_ = param[30]
            penalty_ = param[31]

            run = custom_run(model_, experiment_, obs_data_)
            
            logging.critical(f'Starting DE exploration Run {run}/{len(combinations)} {param}')

            DE_model = DEModelClass(NP, G, F, CR, mutation_type, NPI, init, track_length,
                                    F_refine, F_delta, lowerF, upperF,
                                    mutation_refine, refine_param, 
                                    CR_refine, CR_delta, lowerCR, upperCR,
                                    return_method, error_metric,    
                                    run_enh, obs_data_, experiment_, physical_, penalty_)
            
            # add CC data based on experiment
            # add chronometer

            logging.info(f'loading worksheet chronometer {obs_data_path}')
            cData = read_ods(obs_data_path, sheet='chronometer')
            logging.info(f'original CC data {len(cData)}')
            if 'exclusion' in experiment_:
                cData = cData[cData['Use'] != 'low-z-exclusion'].copy()
            logging.info(f'check CC data {len(cData)}')
            columns = ['z', 'H(z)', 'sigmaH(z)']
            cData = cData[columns]
                                
            # checks

            if burn_in >= G: 
                logging.info(f'skipping NP {NP} burn_in {burn_in}')
                continue
            
            # MCMC Class

            MCMC = MCMCClass(mcmc_args, burn_in, error_dist, error_std, run, pred_post_sample)

            # run DE and return resultant best-fitting candidate

            DE_model.set_model(model_)
            DE_model.set_run(run)
            if seed_ == None:
                run_seed = random.randint(0, 5000)
                DE_model.set_seed(run_seed)
                np.random.seed(DE_model.seed)
            else:
                DE_model.set_seed(seed_)
                np.random.seed(DE_model.seed)
            optimum_point, gen_points, dfs, mcmc_chain, X_train, y_train, cy_train, cX_train, cy_train_std = differential_evolution(DE_model, MCMC, z_tilde, mu_tilde, L,
                                                                                                                                        uncorr_bao, uncorr_bao_error, uncorr_bao_indices,
                                                                                                                                        cData,
                                                                                                                                        corr_aniso_bao, aniso_bao_cov, aniso_bao_indices)
            master.append(dfs)

            NP_indices = list(np.arange(0,NP))
            ycol=None
            y_test = None
            test_data = None
            test_x = None

            if not MCMC.run_mcmc and False:
                args2 = optimum_point, gen_points, dfs, X_train_scaled, y_train, y_test
                post_de_args = obs_data, Data, test_data, test_x, error_metric,\
                        models,ycol, DE_model, NP_indices, return_method, print_master, NP, MCMC, DE_model
                models, data = post_DE(post_de_args, args2)
            
            if MCMC.run_mcmc:
                args2 = gen_points, dfs, X_train, y_train, y_test, bao
                post_de_mcmc_args = DE_model.obs_data, error_metric, DE_model, MCMC, DE_model, cy_train, cX_train, cy_train_std 
                models, diags = post_DE_MCMC(post_de_mcmc_args, args2, mcmc_chain, G, MCMC, models)
                diag_list.append(diags)
            
            run = run + 1

        # except:
        #     run = run + 1
        #     logging.info(f'error run {run}')            

    # collect results

    full_data = pd.concat(master, sort=False)
    #mdata = pd.concat(models, sort=False)
    ddiags = pd.concat(diag_list, sort=False)

    # runtime

    time_taken = datetime.now() - start
    print(f'runtime was {time_taken}')
    
    # output full data

    kfc = (f'DDE', 'cosmology')
    out_dir = r'../output'
    output_name = '-'.join(kfc)
    output_loc = os.path.join(out_dir + os.sep + output_name + '.csv')
    #logging.critical(f'Saving to {output_loc}')
    #full_data.to_csv(output_loc)
    
    # slice exit generation

    for_agg = full_data[full_data['Exit'] == 'True' ].copy()

    # refine count

    ref_count = return_refine_count(full_data)

    keys = ['Run', 'Parameter', 'num_samples', 'penalty_']
    cols = ['Bulk ESS', 'Tail ESS', 'rhat']
    mdags = return_mean_diags(ddiags, keys, cols)
    
    # output summary data

    t = datetime.today()
    today_ = t.strftime('%Y-%m-%d')

    kfc = (f'{title}', today_) 
    out_dir = r'../output'
    output_name = '-'.join(kfc)
    output_loc = os.path.join(out_dir + os.sep + output_name + '.ods')
    logging.critical(f'Saving to {output_loc}')

    with pd.ExcelWriter(output_loc ) as writer:
        for_agg.to_excel(writer, sheet_name = 'training_exit', index=False)
        ref_count.to_excel(writer, sheet_name = 'refine_count')
        mdags.to_excel(writer, sheet_name = 'diags')


def return_mean_diags(df, keys, cols):
    df = df.groupby(keys)[cols].mean().reset_index()
    return df



if __name__ == '__main__':
    main(sys.argv[1:])
