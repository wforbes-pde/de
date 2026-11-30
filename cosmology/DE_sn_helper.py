import pandas as pd
import numpy as np
import itertools
import os
import sys
import logging
import random
import matplotlib.pyplot as plt
from scipy.linalg import svd
from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering
from sklearn.neighbors import NearestCentroid
from sklearn.cluster import AgglomerativeClustering

from itertools import permutations

from DE_matrix_sn import constrain_boundary, new_fitness

def reduce_redshift(n_bins):

    file_path = r'../data/Pantheon+SH0ES.dat'
    logging.info(f'loading SNe Ia data {file_path}')
    df = pd.read_csv(file_path, sep=r'\s+', engine='python')
    N = len(df)

    file_path = r'../data/Pantheon+SH0ES_STAT+SYS.cov'
    logging.info(f'loading SNe Ia data {file_path}')
    cov_raw = np.loadtxt(file_path)
    # Pantheon+ .cov files often start with N on the first line; reshape to (N, N)
    if cov_raw.ndim == 1 and cov_raw.size == N * N + 1:
        C_full = cov_raw[1:].reshape((N, N))
    else:
        C_full = cov_raw.reshape((N, N))  

    z = df["zHD"].to_numpy()
    mu = df["MU_SH0ES"].to_numpy()

    # 2. Define ~240 redshift bins (e.g., quantile bins for even counts across zHD)
    #n_bins = 240
    bin_edges = np.quantile(z, np.linspace(0.0, 1.0, n_bins + 1))
    bin_idx = np.clip(np.digitize(z, bin_edges[1:-1], right=True), 0, n_bins - 1)

    # 3. Build row-normalized projection matrix W (shape: M x N)
    active_bins = np.unique(bin_idx)
    M = len(active_bins)
    W = np.zeros((M, N), dtype=float)
    z_tilde = np.zeros(M, dtype=float)

    for row, b in enumerate(active_bins):
        mask = np.where(bin_idx == b)[0]
        # Example: inverse-variance weights within the bin, normalized to sum to 1
        # (You can swap in GLS weights using C_full[np.ix_(mask, mask)] if desired)
        diag_var = np.diag(C_full)[mask]
        raw_w = 1.0 / diag_var
        w_norm = raw_w / np.sum(raw_w)

        W[row, mask] = w_norm
        z_tilde[row] = np.sum(w_norm * z[mask])  # or np.mean(z[mask])

    # Verify every row sums to 1
    assert np.allclose(W.sum(axis=1), 1.0)

    # 4. Project distance modulus and covariance matrix
    mu_tilde = W @ mu
    C_tilde = W @ C_full @ W.T
    C_tilde = 0.5 * (C_tilde + C_tilde.T)  # enforce exact symmetry

    # Precompute Cholesky factor for fast, stable DE-MCMC chi^2 evaluations
    L = np.linalg.cholesky(C_tilde)
    
    return z_tilde, mu_tilde, L

def custom_run(model_, experiment_, obs_data):
    full = f'{model_}-{experiment_}'

    if obs_data == 'supernova+chronometer':
        run = 0
    if obs_data == 'supernova+chronometer+bao':
        run = 1
    if obs_data == 'supernova+chronometer+bao+cmb':
        run = 2

    if full == 'DDE-exclusion':
        run = run + 100

    if full == 'CDM-inclusion':
        run = run + 300

    if full == 'CDM-exclusion':
        run = run + 400
    return run

class DEModelClass():
    
    def __init__(self, NP, g, F, CR, mutation_type, NPI, init, track_length,
                    F_refine, F_delta, lowerF, upperF,
                    mutation_refine, refine_param, 
                    CR_refine, CR_delta, lowerCR, upperCR,
                    return_method, error_metric, 
                    run_enh, obs_data, experiment_, physical_, penalty_):
        
        self.NP = NP
        self.g = g
        self.F = F
        self.CR = CR
        self.dir_path = r'/home/wesley/repos/data'

        self.mutation_type = mutation_type
        self.F_delta = F_delta
        self.NPI = NPI
        self.init = init
        self.lowerF = lowerF
        self.upperF = upperF
        self.track_length = track_length
        self.refine_param = refine_param
        self.F_refine = F_refine        
        self.mutation_refine = mutation_refine

        self.lowerCR = lowerCR
        self.upperCR = upperCR
        self.CR_refine = CR_refine
        self.CR_delta = CR_delta
       
        self.return_method = return_method        
        self.error_metric = error_metric
        self.run_enh = run_enh
        self.obs_data = obs_data
        self.return_F_CR = return_F_CR
        self.return_mutation_list = return_mutation_list
        self.return_mutation_type = return_mutation_type
        self.mutation = mutation
        self.crossover_broadcast = crossover_broadcast
        self.return_running_avg_residual = return_running_avg_residual
        self.perform_svd_filter = perform_svd_filter
        self.perform_svd_scalar = perform_svd_scalar
        self.perform_svd_exp = perform_svd_exp
        self.perform_svd_log = perform_svd_log
        self.perform_clustering = perform_clustering
        self.perform_clustering_search = perform_clustering_search
        self.perform_search = perform_search
        self.fitness_index_replacement = fitness_index_replacement
        self.plot = plot
        self.exhaustive_mutation = exhaustive_mutation
        self.random_uniform = random_uniform
        self.clean_chain = clean_chain
        self.experiment = experiment_
        self.physical = physical_
        self.c, self.Omega_r, self.rs, self.theta_star, self.theta_star_sigma, self.z_star = physical_
        self.penalty_ = penalty_
        self.cluster_array = cluster_array
        self.random_uniform = random_uniform

    def set_run(self, run):
        self.run = run

    def set_seed(self, seed):
        self.seed = seed

    def set_dim(self, dim):
        self.dim = dim

    def set_model(self, model):
        self.model = model

    def set_w_length(self, w_length):
        self.w_length = w_length



class SupernovaDataClass():
    
    def __init__(self):
    
        # self.x_cols = x_cols
        # self.target = target

        # Pantheon+SH0ES

        file_path = r'../data/Pantheon+SH0ES.dat'
        logging.info(f'loading {file_path}')
        pan = pd.read_csv(file_path, sep=r'\s+', engine='python')



        pan_z_array = np.array(pan['zHD'])
        pan_z_array = pan_z_array.reshape(len(pan_z_array),1)

        pan_mu_array = np.array(pan['MU_SH0ES'])
        pan_mu_array = pan_mu_array.reshape(len(pan_mu_array),1)

        file_path = r'../data/Pantheon+SH0ES_STAT+SYS.cov'
        logging.info(f'loading {file_path}')
        pan_cov = pd.read_csv(file_path, sep=r'\s+', engine='python')
        N1 = len(pan)
        pan_cov = np.array(pan_cov)
        pan_cov = pan_cov.reshape(N1,N1)

        # SCPUnion2.1

        file_path = r'../data/SCPUnion2.1_mu_vs_z.txt'
        logging.info(f'loading {file_path}')
        scp = pd.read_csv(file_path, sep=r'\s+', engine='python', header=None)
        scp.columns = ['Supernova Name', 'Redshift', 'Distance Modulus', 'Distance Modulus Error', 'lowmassprob']
        scp_z_array = np.array(scp['Redshift'])
        scp_z_array = scp_z_array.reshape(len(scp_z_array),1)

        scp_mu_array = np.array(scp['Distance Modulus'])
        scp_mu_array = scp_mu_array.reshape(len(scp_mu_array),1)

        file_path = r'../data/SCPUnion2.1_covmat_sys.txt'
        logging.info(f'loading {file_path}')
        scp_cov = pd.read_csv(file_path, sep=r'\s+', engine='python', header=None)
        N2 = len(scp)
        scp_cov = np.array(scp_cov)
        scp_cov = scp_cov.reshape(N2,N2)

        ########

        z_array = np.vstack((pan_z_array,scp_z_array))
        mu_array = np.vstack([pan_mu_array,scp_mu_array])


class MCMCClass():
    
    def __init__(self, mcmc_arg, burn_in, error_dist, error_std, 
                 run, pred_post_sample):
        
        run_mcmc, multiple_chain,chains = mcmc_arg
        self.run_mcmc = run_mcmc
        self.burn_in = burn_in
        self.error_dist = error_dist
        self.error_std = error_std
        self.run = run
        self.pred_post_sample = pred_post_sample
        self.multiple_chain = multiple_chain
        self.chains = chains
        self.run_mcmc_arg = mcmc_arg
        self.serial_chain_MCMC = serial_chain_MCMC
        self.multiple_chain_MCMC = multiple_chain_MCMC
        self.print = True

    def setup_mcmc_array(self, NP, G, dim):
        
        if self.multiple_chain:
            num_chains = self.chains
            num_samples = G-self.burn_in
            W0 = np.full((num_chains, num_samples, dim, 1), np.nan, dtype=np.float32)
        
        if not self.multiple_chain:
            num_samples = G-self.burn_in
            W0 = np.full((num_samples, dim, 1), np.nan, dtype=np.float32)

        return W0

    def set_acceptance_rate(self, rate):
        self.acceptance_rate = rate

    def set_top_chains(self, gen_fit_values, chains):
        if chains is not None:
            top_chains = np.argpartition(gen_fit_values, chains-1)[:chains]
            self.top_chains = list(top_chains)
        else:
            self.top_chains = []



def plot_autocorrelation(key, p, q, test, parameter, run):

    #plt.figure(figsize=(18,6))
    lags_ = len(test)/4
    plot_acf(test, lags=lags_, markersize=1)
    
    #plt.xlabel('Lag')
    #plt.ylabel('AutoCorrelation')
    #plt.legend(fontsize = 10, loc='upper left')

    dir_path = '/home/wesley/repos/auto'
    kfc = (key, ' Chain Autocorrelation', str(p), str(q), ' Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300)
    #plt.show()
    #plt.close('all')
    plt.clf()



def plot_weight_trace_plot(key, p, q, test, run, chain_slice):

    x_ = np.arange(0,len(test))
    #plt.figure(figsize=(12,6))
    plt.plot(x_, test,  label='chain', linewidth=0.5)
    
    plt.xlabel('Index')
    plt.ylabel('Value')
    #plt.legend(fontsize = 10, loc='upper left')

    dir_path = '/home/wesley/repos/trace'
    kfc = (key, ' Trace Plot', str(p), str(q), 'ChainSlice', str(chain_slice), ' Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300, bbox_inches = 'tight')
    plt.clf()
    #plt.close('all')

def plot_CI(dataset, dtcol, samples_pred, obs_data, daytype, run, mm):
    fig, ax = plt.subplots(figsize=(18,6)) # 18,6

    ax.plot(dataset[dtcol], dataset['pred_mean'], label='Mean', linewidth=1, color='black')
    #ax.plot(dataset[dtcol], dataset['actual'], label='Actual', linewidth=1, color='red')
    ax.set_aspect('auto') 

    lower = np.percentile(samples_pred, 5, axis=0)
    upper = np.percentile(samples_pred, 95, axis=0)
    plt.fill_between(dataset['datetime'], dataset['lower'], dataset['upper'], alpha=0.5, label='5% and 95% confidence interval', color='cornflowerblue')
    plt.legend()
    plt.margins(x=0)
    plt.tight_layout()
    plt.xlabel('datetime')
    plt.ylabel('kWh')

    dir_path = '/home/wesley/repos/'
    kfc = ('Credible Interval', mm, obs_data, str(daytype), 'Run', str(run))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    plt.savefig(output_loc, dpi=300)
    plt.clf()



def random_uniform(gen_points, total):

    xgp_W0 = gen_points
    low_ = -1e-1 # -1e-3
    high_ = 1e-1 # 1e-3

    # create random 3d arrays

    m,n = xgp_W0.shape
    repeated_xgp_W0 = np.repeat(xgp_W0, repeats=total, axis=0)
    m_,n_ = repeated_xgp_W0.shape
    X_W0 = np.random.uniform(low=low_, high=high_, size=(m_,n))
    rgp_W0 = repeated_xgp_W0.copy() + X_W0

    return rgp_W0


def svd_space(M, alpha):

    # M = weight matrix
    # alpha = percent of singular values to filter - unused!!
    # alpha = how many singular values to exclude

    U, S, V_T = svd(M)
    w0 = len(S)    
    Sigma = np.zeros((M.shape[0], M.shape[1]))

    S_ = np.diag(S)        
        
    #k = int(w0*alpha)
    S_[w0-alpha:] = 0
    Sigma[:w0, :w0] = S_
    M_ = U @ Sigma @ V_T
    return M_

def reconstruct_SVD(U, S, V_T):

    Sigma = np.zeros((U.shape[0], V_T.shape[1]))

    # populate Sigma with n x n diagonal matrix

    S_ = np.diag(S)
    w = len(S)
    Sigma[:w, :w] = S_
    M_ = U @ Sigma @ V_T
    return M_


def cluster_array(xgp, clustering_type, num_of_clusters):    
    #d = len(xgp)
    d = 10
    a,b = xgp.shape
    c = a*b
    X = xgp.copy()

    # predetermined number of clusters for kmeans, spectral

    if clustering_type == 'kmeans':

        kmeans = KMeans(n_clusters=num_of_clusters, n_init=10) # random_state=42
        kmeans.fit(X)        
        c_kmeans = kmeans.predict(X)
        centers = kmeans.cluster_centers_
        clabels = c_kmeans

    # spectral clustering n_neighbors = num_of_clusters,

    if clustering_type == 'spectral':
        sc = SpectralClustering(n_clusters=num_of_clusters, n_init=10, affinity='nearest_neighbors', 
                                n_neighbors = d).fit(X)  # random_state=42

        # determine centers from clustering

        df = pd.DataFrame.from_dict({
                'id': list(sc.labels_) ,
                'data': list(X) })
        centers = pd.DataFrame(df['data'].tolist(),index=df['id'] ).groupby(level=0).mean().agg(np.array,1)
        centers = centers.reset_index(drop = True)
        centers = np.array([np.broadcast_to(row, shape=(b)) for row in centers])
        clabels = sc.labels_

   
    # agglomerative

    if clustering_type == 'agg':
        # agg = AgglomerativeClustering(n_clusters=num_of_clusters)
        # c_means = agg.fit_predict(X)
        # clf = NearestCentroid()
        # clf.fit(X, c_means)
        # centers = clf.centroids_
        # clabels = c_means

        agg = AgglomerativeClustering(n_clusters=num_of_clusters)
        clabels = agg.fit_predict(X)

        centers = np.array([
            X[clabels == i].mean(axis=0)
            for i in range(num_of_clusters) ])

    return centers

def create_bootstrap_samples(x_data, y_data, num_samples, ratio_):

    x_dict = {}
    y_dict = {}

    kfold_boot = False
    standard_boot = False
    new_boot = True

    if standard_boot: 
        l = len(x_data)
        x_ = pd.DataFrame(x_data)
        y_ = pd.DataFrame(y_data)

        for k in np.arange(0,num_samples):
            i_ = np.random.choice(l, size=int(l*ratio_), replace=True)
            xdf = x_.iloc[ list(i_),:]
            ydf = y_.iloc[ list(i_),:]

            x_dict[k] = xdf
            y_dict[k] = ydf

    if kfold_boot:
    
        # k-fold?

        # Split into num_samples = NP disjoint subsets

        x_disjoint = np.array_split(x_data, num_samples)
        y_disjoint = np.array_split(y_data, num_samples)

        for k in np.arange(0,num_samples):
            x_dict[k] = x_disjoint[k]
            y_dict[k] = y_disjoint[k]
    
    if new_boot:
        m_,n_ = x_data.shape
        l = len(x_data)
        size_ = int(l*ratio_)
        size_y = len(y_data)
        x_dict = np.zeros((num_samples,size_,n_))
        y_dict = np.zeros((num_samples,size_,1))
        
        x_ = pd.DataFrame(x_data)
        y_ = pd.DataFrame(y_data)

        for k in np.arange(0,num_samples):
            i_ = np.random.choice(l, size=size_, replace=True)
            xdf = x_.iloc[ list(i_),:]
            ydf = y_.iloc[ list(i_),:]

            x_dict[k,:,:] = xdf
            y_dict[k,:,:] = ydf

    return x_dict, y_dict



def return_distribution_mode(Wp, W, key, DE_model, multiple_chain, MCMC, model_name):

    # handle single or multiple chains

    if not multiple_chain:
        derta, T = return_single_chain_estimate(W, DE_model, key, MCMC, model_name)

    if multiple_chain:
        derta, T = return_multiple_chain_estimate(W, DE_model, MCMC, model_name)
    
    plt.close('all')
    return derta, T




def clean_chain(W):
    """
    Remove unwritten / sentinel rows from the MCMC chain.
    Works with the NaN-initialised array.
    """
    if W.ndim == 1:
        return W[~np.isnan(W)]
    
    if W.ndim == 2:
        # shape (num_samples, dim)
        valid = ~np.isnan(W).any(axis=1)
        return W[valid]
    
    if W.ndim == 3:
        # shape (num_samples, dim, 1) or (chains, num_samples, dim)
        valid = ~np.isnan(W).any(axis=tuple(range(1, W.ndim)))
        return W[valid]
    
    raise ValueError(f"Unexpected chain ndim = {W.ndim}")

  



def return_single_chain_estimate(W, DE_model, key, MCMC, model_name):

    run = DE_model.run
    df_list = []
    logging.info(f'starting MCMC run {run}')

    labels = [r'$\Omega_M$', r'$\Omega_k$', r'$\Omega_\Lambda$', r'$H_0$']
    label_len = 3

    c,a,b = W.shape # shape of
    #M = np.zeros((a,b))

    # length of chain

    if MCMC.pred_post_sample not in ['default']:
        total_sample_length = MCMC.pred_post_sample
    else:
        total_sample_length = len(W)

    # 3d array W=T

    T = W
    T = clean_chain(T)
    
    plt.figure(1,figsize=(12,6),) # hist plot
    plt.figure(2, figsize=(12,6)) # trace plot
    #plt.figure(3, figsize=(12,6)) # autocorr
    plt.figure(4, figsize=(12,6)) # autocorr
    #plt.suptitle(f"{key}", fontsize = 14)
    c=1
    d=1
    e=0

    save_csv = False
    # create the figure and axes
    fig, axes = plt.subplots(a, b, sharex=True, sharey=True, squeeze=False, figsize=(12,6))
    #print(f'a {a} b {b}')
    for p in np.arange(0,a):
        for q in np.arange(0,b):
            chain_vector = T[-total_sample_length:,p,q]

            # save to csv

            if (p <= label_len) and save_csv: # 3 and 4 below if DDE
                kfc = (model_name, 'cosmo', 'Histogram', labels[p], 'Run', str(run),)
                output_name = ' '.join(kfc)
                dir_path = '/home/wesley/repos/dde-output'
                output_loc = os.path.join(dir_path + os.sep, output_name + '.csv')
                logging.info(f'saving to {output_loc}')
                pd.DataFrame(chain_vector).to_csv(output_loc)

            # plot weight histogram
            
            if MCMC.print and (p <= label_len): # 3 and 4 below if DDE
                logging.info(f'starting {labels[p]} hist')
                plt.figure(1)
                plt.subplot(label_len+1, 1, p+1)
                plt.hist(chain_vector, bins='auto', label=labels[p])
                plt.legend(fontsize = 10, loc='upper right')
                #plt.show()
                c=c+1

            # plot trace plot

            if MCMC.print and p <= 3: # 3 and 4 below if DDE
                plt.figure(2)
                plt.subplot(4, 1, p+1)
                x_ = np.arange(0,len(chain_vector))
                plt.plot(x_, chain_vector, label=labels[p], linewidth=0.5)
                plt.legend(fontsize = 10, loc='upper right')
                plt.xlabel('Index')
                plt.ylabel('Value')
                #plt.show()
                d=d+1
            
            # autocorrelation

            # Assume `samples` is your MCMC output, shape (n_chains, n_draws)
            # or (n_draws,) for a single chain
            az_data = az.from_dict({
                "posterior": {
                    "param": np.asarray(chain_vector)[None, :]
                }
            })

            ess = az.ess(az_data, var_names=["param"])
            tail_ess = az.ess(az_data, var_names=["param"], method="tail")

            ess_value = ess["param"].values.item()
            tail_ess_value = tail_ess["param"].values.item()

            # print(f"Bulk ESS: {ess:.0f}")
            # print(f"Tail ESS: {tail_ess:.0f}")   
            if (p <= label_len):
                parameter = labels[p]
                subparameter = None
            else:
                comp = p+q
                parameter = 'w(z)'
                subparameter = f'{comp}'

            df = pd.DataFrame({'Run':[DE_model.run], 'Parameter':[parameter], 'SubParameter':[subparameter], 
                               'Bulk ESS':[ess_value], 'Tail ESS':[tail_ess_value], 'num_samples':[c], 
                               'Model':[model_name], 'penalty_':[DE_model.penalty_], 'rhat':[1],
            })   
            df_list.append(df)

            if MCMC.print and p==q and p <= 4 and False:
                figs = plt.figure(3)
                lags_ = len(chain_vector)/4
                #plot_acf(chain_vector, ax=axes[p][q],lags=lags_, markersize=1)
                plot_acf(chain_vector, ax=axes[p][0],lags=lags_, markersize=1)
                #plt.legend(fontsize = 10, loc='upper right') not used
                label_=str(p) + str(q)
                #axes[p][q].legend([label_] ,loc='upper right', fontsize = 'x-small')
                axes[p][0].legend([label_] ,loc='upper right', fontsize = 'x-small')
                e=e+1
    
    if MCMC.print:
    
        # hist plot

        plt.figure(1)
        plt.suptitle("Cosmological Parameter", fontsize = 14)
        kfc = (model_name, 'cosmo', 'Histogram', str(p), str(q), 'Run', str(run))
        output_name = ' '.join(kfc)
        dir_path = '/home/wesley/repos/hist'
        output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
        logging.info(f'Saving to {output_loc}')
        plt.tight_layout()
        plt.savefig(output_loc, dpi=300, bbox_inches = 'tight')   
        plt.clf()

        # trace plot

        plt.figure(2)
        #plt.suptitle(f"{key}", fontsize = 14)
        dir_path = '/home/wesley/repos/trace'
        kfc = (model_name, key, 'Trace Plot', str(p), str(q), 'Run', str(run))
        output_name = ' '.join(kfc)
        output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
        logging.info(f'Saving to {output_loc}')
        plt.tight_layout()
        plt.savefig(output_loc, dpi=300, bbox_inches = 'tight')
        plt.clf()

        # autocorrelation plot

        # plt.figure(3)
        # dir_path = '/home/wesley/repos/auto'
        # kfc = (model_name, key, 'Chain Autocorrelation', str(p), str(q), 'Run', str(run), eos)
        # output_name = ' '.join(kfc)
        # output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
        # logging.info(f'Saving to {output_loc}')
        # plt.tight_layout()
        # plt.savefig(output_loc, dpi=300)
        # plt.clf()        

    derta = pd.concat(df_list, sort=False)
    return derta, T


def return_multiple_chain_estimate(W, DE_model, MCMC, model_name):

    run = DE_model.run
    df_list = []

    logging.info(f'starting MCMC run {run}')

    labels = [r'$\Omega_M$', r'$\Omega_k$', r'$\Omega_\Lambda$', r'$H_0$']
    label_len = 3

    d_,c_,a,b = W.shape

    # slices = []
    # for i in range(MCMC.chains):
    #     slices.append(W[i])
    # chain_sample = np.concatenate(slices, axis=0)

    # 3d array
    
    # chain_sample = clean_chain(chain_sample)
    # num_samples = len(chain_sample)

    #logging.info(f'chain_sample shape {chain_sample.shape}')
    save_csv = True
    for p in np.arange(0,a):
        for q in np.arange(0,b):

            chain_vector = W[:,:,p,q]
            chain_vector = chain_vector[:,1:]
            chain_vector = clean_chain(chain_vector)
            d_, c_ = chain_vector.shape

            # save to csv

            if (p <= label_len) and save_csv: # 3 and 4 below if DDE
                kfc = (model_name, 'cosmoM', 'Histogram', labels[p], 'Run', str(run),)
                output_name = ' '.join(kfc)
                dir_path = '/home/wesley/repos/dde-output'
                output_loc = os.path.join(dir_path + os.sep, output_name + '.csv')
                logging.info(f'saving to {output_loc}')
                pd.DataFrame(chain_vector.T).to_csv(output_loc, index=False)
            

            az_data = az.from_dict({
                "posterior": {
                    "param": np.asarray(chain_vector)
                }
            })

            ess = az.ess(az_data, var_names=["param"], method="bulk")
            tail_ess = az.ess(az_data, var_names=["param"], method="tail")
            
            # ess = az.ess(az_data, var_names=["param"])
            # tail_ess = az.ess(az_data, var_names=["param"], method="tail")

            ess_value = ess["param"].values.item()
            tail_ess_value = tail_ess["param"].values.item()

            rhat = az.rhat(az_data)
            rhat_value = rhat["param"].values.item()
  
            if (p <= label_len):
                parameter = labels[p]
                subparameter = None
            else:
                comp = p+q
                parameter = 'w(z)'
                subparameter = f'{comp}'

            df = pd.DataFrame({'Run':[DE_model.run], 'Parameter':[parameter], 'SubParameter':[subparameter], 'Bulk ESS':[ess_value], 'Tail ESS':[tail_ess_value],                         
                               'Model':[model_name], 'num_samples':[d_*c_],  'penalty_':[DE_model.penalty_], 'rhat':[rhat_value],
            })   
            df_list.append(df)

    derta = pd.concat(df_list, sort=False)
    chain_sample = None
    return derta, chain_sample


def plot_chains_trace(DE_model, MCMC, model_name, chains):

    run = DE_model.run

    labels = [r'$\Omega_M$', r'$\Omega_k$', r'$\Omega_\Lambda$', r'$H_0$']
    label_len = 3
    num_chains,num_samples,a,b = chains.shape 

    for p in np.arange(0,a):
        for q in np.arange(0,b):

            if p <= label_len:
                # loop through the chains
                fig, ax = plt.subplots(num_chains, 1, figsize=(18, 14), constrained_layout=True) # 18 14
                for i in np.arange(0,num_chains):
                    #logging.info(f'starting chain number {i}')
                    chain_vector = chains[i,:,p,q]
                    chain_vector = clean_chain(chain_vector)                
                    ax = ax.flatten()                
                    ax[i].plot(chain_vector, label=labels[p], linewidth=1,)
                    ax[i].set_aspect('auto') 
                    plt.margins(x=0)
                    ax[i].set_xlabel('', labelpad=10)
                    ax[i].tick_params(axis='both', which='major', labelsize=12)
                ax[i].legend(fontsize=12)
                    
                dir_path = '/home/wesley/repos/'
                kfc = ('Trace Plot M', model_name, labels[p], 'Run', str(run))
                output_name = ' '.join(kfc)
                output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
                logging.info(f'Saving to {output_loc}')
                plt.savefig(output_loc, dpi=300)
                plt.close()
                plt.clf()

    return False



def plot_chains_hist(DE_model, MCMC, model_name, chains):

    run = DE_model.run

    labels = [r'$\Omega_M$', r'$\Omega_k$', r'$\Omega_\Lambda$', r'$H_0$']
    label_len = 3
    num_chains,num_samples,a,b = chains.shape 

    for p in np.arange(0,a):
        for q in np.arange(0,b):

            if p <= label_len:
                # loop through the chains
                fig, ax = plt.subplots(num_chains, 1, figsize=(18, 14), constrained_layout=True) # 18 14
                for i in np.arange(0,num_chains):
                    #logging.info(f'starting chain number {i}')
                    chain_vector = chains[i,:,p,q]
                    chain_vector = clean_chain(chain_vector)                
                    ax = ax.flatten()                
                    ax[i].hist(chain_vector, bins='auto', label=labels[p])
                    ax[i].set_aspect('auto') 
                    plt.margins(x=0)
                    ax[i].set_xlabel('', labelpad=10)
                    ax[i].tick_params(axis='both', which='major', labelsize=12)
                ax[i].legend(fontsize=12)
                    
                dir_path = '/home/wesley/repos/'
                kfc = ('Histogram M', model_name, labels[p], 'Run', str(run))
                output_name = ' '.join(kfc)
                output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
                logging.info(f'Saving to {output_loc}')
                plt.savefig(output_loc, dpi=300)
                plt.close()
                plt.clf()

    return False


def plot_chains_trace_combined(DE_model, MCMC, model_name, chains):

    run = DE_model.run

    labels = [r'$\Omega_M$', r'$\Omega_k$', r'$\Omega_\Lambda$', r'$H_0$']
    label_len = 3
    num_chains,num_samples,a,b = chains.shape 

    for p in np.arange(0,a):
        for q in np.arange(0,b):
            if p <= label_len:
                # loop through the chains                
                plt.figure(figsize=(12,6))
                for i in np.arange(0,num_chains):
                    #chain_vector = clean_chain(chain_vector)                               
                    plt.plot(chains[i,:,p,q], label=f'chain {i}', linewidth=1,)
                #plt.set_aspect('auto') 
                plt.margins(x=0)
                plt.xlabel('', labelpad=10)
                plt.ylabel(labels[p], labelpad=10)
                #plt.tick_params(axis='both', which='major', labelsize=12)
                #plt.legend(fontsize=12)
                
                dir_path = '/home/wesley/repos/'
                kfc = ('Trace Plot MC', model_name, labels[p], 'Run', str(run))
                output_name = ' '.join(kfc)
                output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
                logging.info(f'Saving to {output_loc}')
                plt.savefig(output_loc, dpi=300)
                plt.close()
                plt.clf()

    return False



def plot_kde(key, p, q, x, mode1, run, w):

    #sn.kdeplot(data=pd.DataFrame(x), color="green",fill=True, label=key + str(p) + str(q), bw_adjust=w)
    sn.kdeplot(data=pd.DataFrame(x), color="green", fill=True, label=str(p) + str(q), bw_adjust=w)
    
    plt.legend(fontsize = 10, loc='upper right')
    dir_path = '/home/wesley/repos/hist'
    kfc = (key, ' Matrix KDE', str(p), str(q), ' Run', str(run), str(w))
    output_name = ' '.join(kfc)
    output_loc = os.path.join(dir_path + os.sep, output_name + '.png')
    logging.info(f'Saving to {output_loc}')
    #plt.savefig(output_loc, dpi=300, bbox_inches = 'tight')
    #plt.clf()



def return_F_CR(flag, lowerF, upperF, F_delta, F_, DE_model):

    # ways in which F_CR can vary
    # across generation
    # across index
    # across component

    NP = DE_model.NP
    dim = DE_model.dim

    if flag == 'default':        
        F_W0 = np.full(fill_value=F_,shape=(NP,dim))

    if flag == 'gen_variable':
        movie_list = np.arange(lowerF,upperF,F_delta)
        movie_list = np.round(movie_list,2)
        movie_list = list(movie_list)
        F_ = random.choice(movie_list)
        F_W0 = np.full(fill_value=F_,shape=(NP,dim))

    if flag == 'index_variable':
        F_W = np.random.uniform(low=lowerF, high=upperF, size=(NP,1))
        F_W0 = np.full(fill_value=F_W,shape=(NP,dim))

    if flag == 'dim_variable':
        F_W = np.random.uniform(low=lowerF, high=upperF, size=(1,dim))
        F_W0 = np.full(fill_value=F_W,shape=(NP,dim))

    if flag == 'general': # varies index and dimension        
        F_W0 = np.random.uniform(low=lowerF, high=upperF, size=(NP,dim))

    return F_W0

def return_mutation_type(flag, mutation_list, mutation_default):

    if flag == 'default':
        mutation_W0 = mutation_default

    if flag == 'variable':
        mutation_W0 = random.choice(mutation_list)
    
    return mutation_W0


def return_mutation_list(NP):

    if NP >= 4:
        mutation_list = ['best', 'random']

    if NP >= 6:
        mutation_list = ['best', 'best2', 'random', 'random2',]

    if NP >= 8:
        mutation_list = ['best', 'best2', 'best3', 'random', 'random2', 'random3']

    return mutation_list



def plot(x_train, target, y_t, y_p, label, ext):
    plt.figure(figsize=(16,6))
    plt.plot(x_train, y_t, label='Historical', linewidth=1)
    plt.plot(x_train, y_p, color='m', label=label, linewidth=1)
    plt.xlabel('datetime')
    plt.ylabel(target)
    if target=='LMP':
        plt.ylim(-20,200)
    plt.legend(fontsize = 10, loc='upper left')
    plt.savefig(f'/home/wesley/repos/images/{ext}.png',
                format='png',
                dpi=300,
                bbox_inches='tight')    
    # plt.savefig(f'/home/wesley/repos/images/{label}.png',
    #             format='png',
    #             dpi=300,
    #             bbox_inches='tight')
    #plt.show()
    plt.close()
    #output_loc = f'/home/wesley/repos/images/houston-lmp-denn-v-test-{season}-{run}-{aindex}.csv'
    #y_2023_.to_csv(output_loc)



def serial_chain_MCMC(gen, xfit, zfit, mindex, run_mcmc, ratio, burn_in, j,
                    MCMC, alpha, x_points, z_points, 
                    W0):
    
    # shift

    mgen = gen-burn_in
    
    x_W0 = x_points
    z_W0 = z_points

    MCMC.set_acceptance_rate(0)

    # when proposed candidate improves fitness ratio = 1; otherwise ratio < 1
    m_ = len(z_W0[j])
    if ratio == 1:
        MCMC.set_acceptance_rate(1)
        W0[mgen,:,:] = z_W0[j].reshape(m_,1)
    
    if ratio < 1 and alpha <= ratio:
        MCMC.set_acceptance_rate(1)
        if len(W0) == 0:
            W0[mgen,:,:] = x_W0[j].reshape(m_,1)
        
        if len(W0) > 0:
            W0[mgen,:,:] = z_W0[j].reshape(m_,1)

    if run_mcmc and ratio < 1 and alpha > ratio:
        MCMC.set_acceptance_rate(0)
        if len(W0) == 0:
            W0[mgen,:,:] = x_W0[j].reshape(m_,1)
        
        if len(W0) > 0:
            W0[mgen,:,:] = W0[mgen-1,:,:]
    
    return W0


def multiple_chain_MCMC(gen, xfit, zfit, mindex, run_mcmc, ratio, burn_in, pop_index,
                    MCMC, alpha, x_points, z_points, 
                    W0,):    
        
    # shift

    mgen = gen-burn_in
    j = MCMC.top_chains.index(pop_index)
    
    x_W0 = x_points
    z_W0 = z_points

    MCMC.set_acceptance_rate(0)

    # when proposed candidate improves fitness ratio = 1; otherwise ratio < 1

    # shift

    mgen = gen-burn_in
    
    x_W0 = x_points
    z_W0 = z_points

    MCMC.set_acceptance_rate(0)
    m_ = len(z_W0[j])
    # when proposed candidate improves fitness ratio = 1; otherwise ratio < 1

    if ratio == 1:
        MCMC.set_acceptance_rate(1)
        W0[j,mgen,:,:] = z_W0[pop_index].reshape(m_,1)
    
    if ratio < 1 and alpha <= ratio:
        MCMC.set_acceptance_rate(1)
        if len(W0) == 0:
            W0[j,mgen,:,:] = x_W0[pop_index].reshape(m_,1)
        
        if len(W0) > 0:
            W0[j,mgen,:,:] = z_W0[pop_index].reshape(m_,1)

    if run_mcmc and ratio < 1 and alpha > ratio:
        MCMC.set_acceptance_rate(0)
        if len(W0) == 0:
            W0[j,mgen,:,:] = x_W0[pop_index].reshape(m_,1)
        
        if len(W0) > 0:
            W0[j,mgen,:,:] = W0[j,mgen-1,:,:]
    
    return W0

def return_running_avg_residual(i, value, gen_fitness_list, resid_tracking_list, track_len):
    gen_fitness_list.append(value)
    gen_train_residual = gen_fitness_list[i]-gen_fitness_list[i-1]
    resid_tracking_list.append(gen_train_residual)
    running_avg_residual = sum(resid_tracking_list[-track_len:])/len(resid_tracking_list[-track_len:])
    return gen_fitness_list, gen_train_residual, resid_tracking_list, running_avg_residual


def exhaustive_mutation(NP, elements, x, MCMC, gen_best, mutation_type, key,
                        NN_model, DE_model, F_delta):    

    # mcmc noise addition
    b, c = x[0].shape

    # Generate distinct indices for mutation

    num_indices = determine_num_indices(mutation_type)
    permutations_array = np.array(list(permutations(elements, num_indices)))
    permutations_array = permutations_array[::1000]
    num_perm = len(permutations_array)
        
    lowerF = DE_model.lowerF
    upperF = DE_model.upperF

    F_W0 = DE_model.return_F_CR(DE_model.F_refine, lowerF, upperF, F_delta, DE_model.F, DE_model, NN_model)
    F2_W0 = DE_model.return_F_CR(DE_model.F_refine, lowerF, upperF, F_delta, DE_model.F, DE_model, NN_model)
    F3_W0 = DE_model.return_F_CR(DE_model.F_refine, lowerF, upperF, F_delta, DE_model.F, DE_model, NN_model)

    F_one = F_W0
    F_two = F2_W0
    F_three = F3_W0

    F_1, F_2, F_3 = return_F(key, F_one, F_two, F_three)

    # Create a copy of x to store the result
    y = x.copy()  # Shape: (10, 7, 35)
    
    noise = generate_noise(b, c, MCMC, (num_perm, b, c))  # Shape: (10, 7, 35)
    p = mutate_grok_logic(permutations_array, F_1, F_2, F_3, x, mutation_type, gen_best, noise,
                      NP, num_perm)
    y = p.copy()    

    return y, permutations_array



def create_distinct_indices(NP_indices, test, NP, indices, num_selected):
    # Ensure inputs are NumPy arrays
    NP_indices = np.array(NP_indices)  # Shape: (NP,), e.g., (10,)
    indices = np.array(indices)        # Shape: (NP,), e.g., (10,)
    
    # Initialize test as an empty array
    test = np.zeros((len(NP_indices), num_selected), dtype=int)  # Shape: (NP, 3), e.g., (10, 3)
    
    # Generate distinct indices for each NP_index
    for idx, j in enumerate(NP_indices):
        # Create a mask to exclude the current NP_index
        valid_indices = indices[indices != j]  # Exclude j from indices
        # Randomly select num_selected indices without replacement
        selected = np.random.choice(valid_indices, size=num_selected, replace=False)
        test[idx] = selected
    
    return test.tolist()  # Return as list to match original function's output


def mutation(NP, NP_indices, F_one, F_two, F_three, x_weight, MCMC, gen_best_x, mutation_type, key):
    y = mutate_(NP, NP_indices, F_one, F_two, F_three, x_weight, MCMC, mutation_type, gen_best_x)
    return y



def determine_num_indices(mutation_type):
        
    if mutation_type == 'random':
        num_selected = 3

    if mutation_type == 'random2':
        num_selected = 5

    if mutation_type == 'random3':
        num_selected = 7    

    if mutation_type == 'best':
        num_selected = 2

    if mutation_type == 'best2':
        num_selected = 4

    if mutation_type == 'best3':
        num_selected = 6

    return num_selected


def mutate_logic(test, F, F2, F3, x, mutation_type, gen_best, noise,
                      NP, NP_indices):
    
    if mutation_type in ['random']:
        i = test[:, 0]  # Shape: (10,)
        j = test[:, 1]  # Shape: (10,)
        k = test[:, 2]  # Shape: (10,)
        v1 = x[j]       # Shape: (10, 7, 35)
        v2 = x[k]       # Shape: (10, 7, 35)

    if mutation_type in ['best']:
        j = test[:, 0]  # Shape: (10,)
        k = test[:, 1]  # Shape: (10,)
        v1 = x[j]
        v2 = x[k]    
    
    if mutation_type in ['random2']:
        i = test[:, 0]  # Shape: (10,)
        j = test[:, 1]  # Shape: (10,)
        k = test[:, 2]  # Shape: (10,)
        l = test[:, 3]
        m = test[:, 4]
        v1 = x[j]
        v2 = x[k]
        v3 = x[l]
        v4 = x[m]
        
    if mutation_type in ['best2']:
        j = test[:, 0]  # Shape: (10,)
        k = test[:, 1]  # Shape: (10,)
        l = test[:, 2]
        m = test[:, 3]
        v1 = x[j]
        v2 = x[k]
        v3 = x[l]
        v4 = x[m]

    if mutation_type in ['random3']:    
        i = test[:, 0]  # Shape: (10,)
        j = test[:, 1]  # Shape: (10,)
        k = test[:, 2]  # Shape: (10,)
        l = test[:, 3]
        m = test[:, 4]
        n = test[:, 5]
        o = test[:, 6]
        v1 = x[j]
        v2 = x[k]
        v3 = x[l]
        v4 = x[m]
        v5 = x[n]
        v6 = x[o]

    if mutation_type in ['best3']:         
        j = test[:, 0]  # Shape: (10,)
        k = test[:, 1]  # Shape: (10,)
        l = test[:, 2]
        m = test[:, 3]
        n = test[:, 4]
        o = test[:, 5]
        v1 = x[j]
        v2 = x[k]
        v3 = x[l]
        v4 = x[m]
        v5 = x[n]
        v6 = x[o]

    if 'best' in mutation_type:
        #base = gen_best
        base = np.full(fill_value=gen_best,shape=noise.shape)
    else:
        i = test[:, 0]  # Shape: (10,)
        #base = x[i]
        base = x[i,:]
        base = np.full(fill_value=base,shape=noise.shape)

    if mutation_type in ['random', 'best']:    
        p = base + F * (v2 - v1) + noise  

    if mutation_type in ['random2', 'best2']: 
        p = base + F * (v2 - v1) + F2 * (v4-v3) + noise

    if mutation_type in ['random3', 'best3']: 
        p = base + F * (v2 - v1) + F2 * (v4-v3) + F3 * (v6-v5) + noise 

    return p


def mutate_(NP, NP_indices, F, F2, F3, x, MCMC, mutation_type, gen_best):
    # mcmc noise addition
    b, c = x.shape

    # Generate distinct indices for mutation
    indices = np.arange(0, NP)
    test = []
    num_indices = determine_num_indices(mutation_type)
    #print(f'{mutation_type} NP {NP} num_indices {num_indices}')
    test = create_distinct_indices(NP_indices, test, NP, indices, num_indices)
    test = np.array(test)  # Shape: (NP, num_selected), e.g., (10, 3)

    # Create a copy of x to store the result
    y = x.copy()  # Shape: (10, 7, 35)

    # Extract vectors using vectorized indexing

    # Generate noise for all elements at once
    shape_ = (len(NP_indices), c) 
    noise = generate_noise(b, c, MCMC, shape_)  # Shape: (10, 7, 35)

    p = mutate_logic(test, F, F2, F3, x, mutation_type, gen_best, noise,
                      NP, NP_indices)

    # new
    y = p.copy()

    return y


def generate_noise(b,c,MCMC,size_):

    run_mcmc = MCMC.run_mcmc
    error_dist = MCMC.error_dist
    error_std = MCMC.error_std

    if run_mcmc and error_dist == 'norm':
        w = np.random.normal(loc=0, scale=error_std, size=size_)

    if run_mcmc and error_dist == 'unif':
        w = np.random.uniform(low= -error_std, high= error_std , size=size_)

    if not run_mcmc:
        w = np.zeros(size_)
    return w


def crossover_broadcast(NP_indices, y, x, CR, key):

    # determine shape

    z = x.copy()
    m,n = x.shape

    # new 

    k_matrix = np.random.uniform(low=0, high=1, size=(m,n))
    k_matrix = k_matrix.astype(np.float32)

    # replace 

    condition = k_matrix < CR
    z[condition] = y[condition]

    # crossover here is component-wise

    return z


def construct_svd_basis(xgp_W0, mindex, maindex, NP_indices):

    sgp_W0 = {}

    for j in NP_indices:
        A = xgp_W0[mindex]
        B = xgp_W0[maindex]
        C = A+B

        U0, S0, V_T0 = svd(A)
        U1, S1, V_T1 = svd(B)
        U2, S2, V_T2 = svd(C)

        w0 = len(S2)       
        S3 = np.zeros((C.shape[0], C.shape[1]))
        S_ = np.diag(S0+S1)
        S3[:w0, :w0] = S_    

        # maybe use a different sv basis?

        D = U2 @ S3 @ V_T2
        sgp_W0[j] = D

    return D


def return_combo_list(functions, r):    
    master = []        
    l = list(itertools.product(functions, repeat=r))    
    return l


def write_gelman(gb_df, data , run):
    dir_path = '/home/wesley/repos/weights'
    output_loc = os.path.join(dir_path + os.sep, f'GB Diagonistic Run {run}' + '.ods')
    #logging.CRITICAL(f'Saving to {output_loc}')
    with pd.ExcelWriter(output_loc) as writer:
        gb_df.to_excel(writer, sheet_name = f'GR Run {run}', index=False)
        data.to_excel(writer, sheet_name = f'Data Run {run}', index=False)
    return True


def return_refine_count(df):
    cols = ['ClusterCount', 'LocalCount', 'n_SVD_Count', 'scalar_SVD_Count', 'log_SVD_Count']
    df.loc[(df['clustering_score'] > 0) & (df['clustering_score'] < df['TrainRMSE']), 'ClusterCount'] = 1
    df.loc[(df['local_score'] > 0) & (df['local_score'] < df['TrainRMSE']), 'LocalCount'] = 1

    df.loc[(df['svd_value'] > 0) & (df['svd_value'] < df['TrainRMSE']), 'n_SVD_Count'] = 1
    df.loc[(df['s_scalar_value'] > 0) & (df['s_scalar_value'] < df['TrainRMSE']), 'scalar_SVD_Count'] = 1
    #df.loc[(df['s_exp_value'] > 0) & (df['s_exp_value'] <= df['TrainRMSE']), 'exp_SVD_Count'] = 1
    df.loc[(df['s_log_value'] > 0) & (df['s_log_value'] < df['TrainRMSE']), 'log_SVD_Count'] = 1

    final = df.groupby(['Run', 'NP'])[cols].sum()
    return final



def perform_clustering_search(NP, X_train, y_train, comparison_value, maindex, DE_model,
                       gen_points, i, cov, bao, bao_sigma, gen_fitness_values,
                        y_train_std, c_, Omega_r, rs, 
                        error_metric, cy_train, cX_train, cy_train_std, cidx,
                        corr_bao, corr_bao_cov):
    
    xgp_W0 = gen_points
    clustering_list = ['kmeans', 'spectral', 'agg']
    #clustering_list = ['agg', 'kmeans']
    clustering_type = random.choice(clustering_list)

    num_of_clusters_list = list(np.arange(2,NP-2))
    if NP == 4:
        num_of_clusters_list = [3]
    #num_of_clusters = random.choice(num_of_clusters_list)
    prelim_errors = []
    num_of_clusters_list = num_of_clusters_list[::2]

    logging.info(f'gen {i} STARTING clustering search {clustering_type}')
    for u in num_of_clusters_list:    
        #logging.info(f'gen {i} STARTING clustering {clustering_type} num_of_clusters {u}')
        cgp_W0 = cluster_array(xgp_W0, clustering_type, u)
        cgp_W0 = constrain_boundary(cgp_W0, Omega_r)

        NP_s = len(cgp_W0)
        p_errors, muCc = new_fitness(y_train, X_train, cgp_W0, y_train_std, NP_s, c_, Omega_r, rs, 
                                        bao, error_metric, cy_train, cX_train, cy_train_std, cidx)
        prelim_errors.append(min(p_errors))
        
    # find num of cluster with minimum fitness

    prelim_errors = np.array(prelim_errors)
    pmin_value = np.amin(prelim_errors)
    pmindex = np.where(prelim_errors == pmin_value)
    pmindex = pmindex[0][0] # index integer
    num_of_clusters = num_of_clusters_list[pmindex]

    logging.info(f'gen {i} STARTING clustering {clustering_type} min num_of_clusters {num_of_clusters}')
    pgp_W0 = cluster_array(xgp_W0, clustering_type, u)
    pgp_W0 = constrain_boundary(pgp_W0, Omega_r)

    NP_s = len(pgp_W0)
    c_errors, muCc = new_fitness(y_train, X_train, cgp_W0, matrix, NP_s, c_, Omega_r, rs, error_metric, 
                chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov)
        
    exh_den = 2
    tech = 'clustering'
    gen_points = fitness_index_replacement(c_errors, comparison_value, cgp_W0, gen_points, NP, exh_den, DE_model.run, i,
                                            gen_fitness_values, tech)
    return gen_points, min(c_errors), clustering_type,num_of_clusters


def perform_clustering(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, gen_fitness_values, matrix, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, omega_gamma, h,  
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L):
    
    xgp_W0 = gen_points
    clustering_list = ['kmeans', 'spectral', 'agg']
    #clustering_list = ['spectral']
    clustering_type = random.choice(clustering_list)

    num_of_clusters_list = list(np.arange(2,NP-2))
    if NP == 4:
        num_of_clusters_list = [3]
    num_of_clusters = random.choice(num_of_clusters_list)
    
    logging.info(f'gen {i} STARTING clustering {clustering_type} num_of_clusters {num_of_clusters}')
    cgp_W0 = cluster_array(xgp_W0, clustering_type, num_of_clusters)
    H0 = cgp_W0[:,3]
    h = H0 / 100.0
    Omega_r = omega_r / h**2
    cgp_W0 = constrain_boundary(cgp_W0, Omega_r)
    NP_s = len(cgp_W0)

    if DE_model.model  == 'CDM':      
        w_length = DE_model.w_length
        cdm_w = np.ones(shape=(NP_s, w_length))*-1
        cdm_wg = np.ones(shape=(NP, w_length))*-1
        cgp_W0 = np.hstack((cgp_W0, cdm_w))
        gen_points = np.hstack((gen_points, cdm_wg))

    c_errors, c_pen = new_fitness(y_train, X_train, cgp_W0, matrix, NP_s, c_, Omega_r, rs, theta_star, theta_star_sigma, z_star,
                                 omega_gamma,  
                chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
    exh_den = 2
    tech = 'clustering'
    gen_points = fitness_index_replacement(c_errors, comparison_value, cgp_W0, gen_points, NP, exh_den, DE_model.run, i,
                                            gen_fitness_values, tech, c_pen)    
    return gen_points, min(c_errors),clustering_type,num_of_clusters



def fitness_index_replacement(rmse_ex, min_value, proposed_points, gen_points, NP, 
                              exh_den, run, i, gen_fitness_values, tech, pen_term):

    p_W0 = proposed_points
    xgp_W0 = gen_points
    valid_indices = np.where(rmse_ex + pen_term < min_value)[0]

    # Sort the valid indices based on their corresponding rmse_ex values
    sorted_valid_indices = valid_indices[np.argsort(rmse_ex[valid_indices])]

    # Number of top indices desired
    top_indices = sorted_valid_indices[:min(NP, len(sorted_valid_indices))]
    top_indices = top_indices[:int(NP/exh_den)]
    t = len(top_indices)

    # Step 4: Get corresponding RMSE values for reference
    top_values = rmse_ex[top_indices] if len(top_indices) > 0 else []     
    
    if len(top_indices) > 0:
        logging.info(f'run {run} gen {i} pop min_value {min_value} {tech} min {min(rmse_ex)} replace {t}')

        # Step 1: Ensure gen_fitness_values is 1D; flatten if necessary
        if gen_fitness_values.ndim > 1:
            gen_fitness_values = gen_fitness_values.flatten()

        sorted_indices = np.argsort(gen_fitness_values)

        # Step 3: Select the bottom n indices (lowest values)
        bottom_indices = sorted_indices[:t]

        xgp_W0[bottom_indices] = p_W0[top_indices].copy()

    gen_points = xgp_W0
    return gen_points

def perform_search(NP, X_train, y_train, comparison_value, maindex, DE_model, current,
                        gen_points, i, gen_fitness_values, matrix, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, omega_gamma, h,  
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L):

    local_ = 10 + (int(current/500) + 1)
    samples = NP*local_
    samples = np.minimum(samples, 40)
    logging.info(f'gen {i} STARTING uniform local search samples {samples}')

    # convert random_uniform to 3d array based

    search_points = DE_model.random_uniform( gen_points, samples)
    H0 = search_points[:,3]
    h = H0 / 100.0
    Omega_r = omega_r / h**2
    search_points = constrain_boundary(search_points, Omega_r)
    NP_s = len(search_points)

    if DE_model.model  == 'CDM':      
        w_length = DE_model.w_length
        cdm_w = np.ones(shape=(NP_s,w_length))*-1
        cdm_wg = np.ones(shape=(NP, w_length))*-1
        search_points = np.hstack((search_points, cdm_w))
        gen_points = np.hstack((gen_points, cdm_wg))

    l_errors, l_pen = new_fitness(y_train, X_train, search_points, matrix, NP_s, c_, Omega_r, rs, theta_star, theta_star_sigma, z_star,
                                 omega_gamma,  
                chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)
    l_fit = min(l_errors)
    l_errors = np.array(l_errors)
    exh_den = 2
    tech = 'local search'
    
    gen_points = fitness_index_replacement(l_errors, comparison_value, search_points, gen_points, NP, exh_den, DE_model.run, i,
                                                    gen_fitness_values, tech, l_pen)

    return gen_points, min(l_errors)


def perform_svd_filter(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, gen_fitness_values, matrix, c_, omega_r, rs, theta_star, theta_star_sigma, z_star, omega_gamma, h,  
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L):
    
    logging.info(f'gen {i} STARTING svd filter')

    # initialize

    ranks = [1,2,3]
    num_samples = len(ranks)
    samples_ = np.zeros((num_samples,len(gen_points[0]),NP), dtype=np.float32)

    S = 0
    for j in ranks:
        test = svd_space(gen_points, j)
        samples_[S] = test.T
        S = S+1

    samples_ = np.concatenate(samples_, axis=1).T
    H0 = samples_[:,3]
    h = H0 / 100.0
    Omega_r = omega_r / h**2
    filter_points = constrain_boundary(samples_, Omega_r)
    NP_s = len(filter_points)

    if DE_model.model  == 'CDM':      
        w_length = DE_model.w_length
        cdm_w = np.ones(shape=(NP_s, w_length))*-1        
        cdm_wg = np.ones(shape=(NP, w_length))*-1
        filter_points = np.hstack((filter_points, cdm_w))
        gen_points = np.hstack((gen_points, cdm_wg))

    f_errors, f_pen = new_fitness(y_train, X_train, filter_points, matrix, NP_s, c_, Omega_r, rs, theta_star, theta_star_sigma, z_star,
                                 omega_gamma,   
                chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, penalty_, L)

    f_fit = min(f_errors)
    f_errors = np.array(f_errors)
    exh_den = 2
    tech = 'svd filter'
    gen_points = fitness_index_replacement(f_errors, comparison_value, filter_points, gen_points, NP, exh_den, DE_model.run, i,
                                                    gen_fitness_values, tech, f_pen)
    return gen_points, min(f_errors) 


def perform_svd_scalar(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, gen_fitness_values, matrix, c_, Omega_r, rs, error_metric, 
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov, L):
    # initialize

    ranks = list(np.arange(0.98,1.02,0.01))
    num_samples = len(ranks)
    samples_ = np.zeros((num_samples,len(gen_points[0]),NP), dtype=np.float32)

    ###############################

    U_W0, S_W0, V_T_W0 = svd(gen_points)
    S = 0   

    for j in ranks:
        test = reconstruct_SVD(U_W0, S_W0*j, V_T_W0)
        samples_[S] = test.T
        S = S+1

    #################################

    samples_ = np.concatenate(samples_, axis=1).T
    filter_points = constrain_boundary(samples_, Omega_r)
    NP_s = len(filter_points)
    f_errors, muCl = new_fitness(y_train, X_train, filter_points, matrix, NP_s, c_, Omega_r, rs, theta_star, theta_star_sigma, z_star,
                                  error_metric, 
                chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov)

    f_fit = min(f_errors)
    f_errors = np.array(f_errors)
    exh_den = 2
    tech = 'svd scalar'
    gen_points = fitness_index_replacement(f_errors, comparison_value, filter_points, gen_points, NP, exh_den, DE_model.run, i,
                                                    gen_fitness_values, tech)
    return gen_points, min(f_errors) 


def perform_svd_log(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, gen_fitness_values, matrix, c_, Omega_r, rs, error_metric, 
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov):   
    
    # initialize

    ranks = list(np.arange(4,5.05,0.05))
    num_samples = len(ranks)
    samples_ = np.zeros((num_samples,len(gen_points[0]),NP), dtype=np.float32)

    ###############################

    U_W0, S_W0, V_T_W0 = svd(gen_points)
    S = 0   

    for j in ranks:
        test = reconstruct_SVD(U_W0, np.log( np.diag(S_W0) + 1)**j, V_T_W0)
        samples_[S] = test.T
        S = S+1
    
    #################################

    samples_ = np.concatenate(samples_, axis=1).T
    filter_points = constrain_boundary(samples_, Omega_r)
    NP_s = len(filter_points)
    f_errors, muCl = new_fitness(y_train, X_train, filter_points, matrix, NP_s, c_, Omega_r, rs, error_metric, 
                chrono_H, chrono_z, chrono_H_std, 
                uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov)

    f_fit = min(f_errors)
    f_errors = np.array(f_errors)
    exh_den = 2
    tech = 'svd log'
    gen_points = fitness_index_replacement(f_errors, comparison_value, filter_points, gen_points, NP, exh_den, DE_model.run, i,
                                                    gen_fitness_values, tech)
    return gen_points, min(f_errors) 
 


def perform_svd_exp(NP, X_train, y_train, comparison_value, maindex, DE_model,
                        gen_points, i, gen_fitness_values, matrix, c_, Omega_r, rs, error_metric, 
                        chrono_H, chrono_z, chrono_H_std, uncorr_bao_H, uncorr_bao_z, uncorr_bao_indices, uncorr_bao_error,     
                        corr_aniso_bao_z, corr_aniso_bao_H, aniso_bao_indices, corr_bao_cov):
    xgp_W0 = gen_points

    dgp_W0, dgp_W1, dgp_W2 = {},{},{}
    test_errors = []

    S = 0
    for k in NP_indices:
        U_W0, S_W0, V_T_W0 = svd(xgp_W0[k])
        U_W1, S_W1, V_T_W1 = svd(xgp_W1[k])
        U_W2, S_W2, V_T_W2 = svd(xgp_W2[k])

        #for j in np.arange(1.05,1.1,0.01):
        for j in np.arange(1.01,1.2,0.01):
            dgp_W0[S] = reconstruct_SVD(U_W0, S_W0*j, V_T_W0)
            dgp_W1[S] = reconstruct_SVD(U_W1, S_W1*j, V_T_W1)
            dgp_W2[S] = reconstruct_SVD(U_W2, S_W2*j, V_T_W2)
            S = S+1

    for s in np.arange(0,S):
        if bootstrapping:
            X_train_ = X_train[s%NP]
            y_train_ = y_train[s%NP]
            m_ = len(y_train_)
            s_exp_value, dv = fitness(X_train_[s%NP], dgp_W0[s], y_train_[s%NP], m_, DE_model.error_metric, NN_model)
        else:
            s_exp_value, dv = fitness(X_train[s%NP], dgp_W0[s], y_train[s%NP], n_, DE_model.error_metric, NN_model)

        test_errors.append(s_exp_value)

        if s_exp_value < min_value:
            #logging.info(f'gen {i} svd exp {s_exp_value} max {max_value}')
            logging.info(f'gen {i} svd exp {s_exp_value} min {min_value}')
            xgp_W0[s%NP] = dgp_W0[s].copy()
            break

    xgp_W0 = gen_points
    return gen_points, s_exp_value 



def post_DE(post_de_args, de_output):
    optimum_point, gen_points, dfs, X_train_scaled, y_train, y_test = de_output
    obs_data, Data, test_data, x_2023, error_metric,\
                            models,ycol, DE_model, NP_indices, return_method, print_master, NP, MCMC, DE_model = post_de_args
    #name = 'DE'
    #success = write_weights( W0_, W1_, W2_, W3_, b0_, b1_, b2_, b3_,run)

    # can derive multiple models from DE run, e.g some sort of model averaging

    # generate bootstrapped samples from original dataset
    # fit model to each
    # produce forecast from each bootstrapped fitted model and take the mean

    # it looks like standard with bootstrapping=True is bumping

    if DE_model.return_method in ['standard']:
        models, data = return_standard(return_method, dfs, optimum_point, x_2023, MCMC, test_data,
                                        Data, error_metric,models, obs_data, print_master, DE_model,
                                        y_test)
    
    return models, data


def posterior_predictive(post_de_mcmc_args, args2, mcmc_chain,G):
    
    gen_points, dfs, X_train, y_train, y_test, bao = args2
    obs_data, error_metric, DE_model, MCMC, DE_model, cy_train, cX_train, cy_train_std = post_de_mcmc_args

    gb_W0 = gen_points

    burn_in = MCMC.burn_in
    pred_post_sample = MCMC.pred_post_sample
    multiple_chain = MCMC.multiple_chain
    model_name = obs_data
    
    W0 = mcmc_chain

    data = dfs[dfs['Exit'] == 'True'].copy()

    # plot each chain

    if multiple_chain:
        plot_chains_hist(DE_model, MCMC, model_name, mcmc_chain)
        #plot_chains_trace(DE_model, MCMC, model_name, mcmc_chain)
        plot_chains_trace_combined(DE_model, MCMC, model_name, mcmc_chain)
        derta, W0_Ta = return_distribution_mode(gb_W0, W0, 'W0', DE_model, multiple_chain, MCMC, model_name)

    if not multiple_chain:

        derta, W0_Ta = return_distribution_mode(gb_W0, W0, 'W0', DE_model, multiple_chain, MCMC, model_name)

    # return all samples for prediction

    if multiple_chain:
        W0_T = W0.reshape(-1, W0.shape[2], W0.shape[3])       

    return data, derta


def post_DE_MCMC(post_de_mcmc_args, args2, mcmc_chain,G, MCMC, models):

    diags_list = []

    # posterior predictive sampling

    top_chains = MCMC.top_chains.copy()
    #num_chains = MCMC.chains
    num_chains = 1

    # for e in np.arange(0,num_chains):
    #     chain = top_chains[:e+1]
    #     data, derta = posterior_predictive(post_de_mcmc_args, args2, mcmc_chain, G, chain, e)
    #     models.append(data)
    #     diags_list.append(derta)

    #chain = top_chains[:e+1]
    data, derta = posterior_predictive(post_de_mcmc_args, args2, mcmc_chain, G)
    models.append(data)
    diags_list.append(derta)

    diags = pd.concat(diags_list,sort=False)
    return models, diags
