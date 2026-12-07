#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Function to compute the Liang-Kleeman information flow (LKIF) from variable xj to variable xi (T) and the corresponding normalization (tau)
Applied to multivariate time series
Based on Liang (2021, 'Normalized multivariate time series causality analysis and causal graph reconstruction', Entropy, https://doi.org/10.3390/e23060679)
Code partly based on Liang's Matlab code (multi_causality_est.m)
Robustness checks made with Chatgpt

Compute the error in T_ji and tau_ji based on normal bootstrap with replacement (resampling of variables) (Docquier et al., 2024; https://doi.org/10.5194/npg-31-115-2024)

Inputs: 
x: matrix of variables with dimension nvar x N (nvar is the number of variables and N is the length of the time series)
dx: dx/dt (tendency)
dt: time step (e.g. 1 month or 1 day)
n_iter: number of bootstrap realizations for computing the error

Outputs:
T: absolute rate of information transfer (dimension nvar x nvar)
tau: relative rate of information transfer (dimension nvar x nvar)
error_T: error in T (dimension nvar x nvar)
error_tau: error in tau (dimension nvar x nvar)

Last updated: 07/12/2026

@author: David Docquier
"""

import numpy as np

def compute_liang_nvar(x,dx,dt,n_iter):
    
    #############
    # 1. Checks #
    #############
    
    # Checks
    if x.ndim != 2 or dx.shape != x.shape:
        raise ValueError("x and dx must have identical 2D shapes")
    if x.shape[1] < 50:
        raise ValueError("At least 50 observations are required")
    if x.shape[0] < 2:
        raise ValueError("At least two variables are required")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")    
    if not np.isfinite(x).all() or not np.isfinite(dx).all():
        raise ValueError("Input data contain NaN or infinite values")        
    if n_iter < 2:
        raise ValueError("At least two bootstrap realizations are required")
    
    #################
    # 2. Dimensions #
    #################
    
    # Dimensions
    nvar = x.shape[0] # number of variables
    N = x.shape[1] # length of the time series (number of observations)
    
    ###################
    # 3. Compute LKIF #
    ###################
    
    # Compute covariances
    X = x - np.mean(x,axis=1,keepdims=True)
    DX = dx - np.mean(dx,axis=1,keepdims=True)
    C = X @ X.T / (N - 1) # covariance matrix
    dC = X @ DX.T / (N - 1) # covariance between x and dx/dt
    
    # Check that variances are not 0 or negative (not to have any division by 0)
    if np.any(np.diag(C) <= 0):
        raise np.linalg.LinAlgError("At least one variable has zero or negative variance")
    
    # Compute C inverse
    if not np.isfinite(np.linalg.cond(C)) or np.linalg.cond(C) > 1e12:
        raise np.linalg.LinAlgError("Covariance matrix is singular or ill-conditioned")
    C_inv = np.linalg.inv(C)

    # Compute absolute (T) and relative (tau) rates of information transfer as well as noise term (g)
    T = np.full((nvar,nvar),np.nan)
    tau = np.full((nvar,nvar),np.nan)
    g = np.zeros(nvar)
    R1 = np.zeros((nvar,N))
    for i in np.arange(nvar):
        a1k = C_inv @ dC[:,i] # estimate a1k coefficients (maximum-likelihood estimator) based on matrix-vector product (see beginning of page 4 in Liang (2014) and Liang's Matlab code a1n)
        
        # Absolute rate of information transfer (T)
        for j in np.arange(nvar):
            T[j,i] = a1k[j] * C[i,j] / C[i,i] # asolute rate of information transfer T(j->i) - eq. (4) of Liang (2021) - same result as using eq. (14) of Liang (2021)
        
        # Noise term (g)
        f1 = np.mean(dx[i,:])
        for k in np.arange(nvar):
            f1 = f1 - a1k[k] * np.mean(x[k,:]) # eq. (11) of Liang (2021)
        R1[i,:] = dx[i,:] - f1
        for k in np.arange(nvar):
            R1[i,:] = R1[i,:] - a1k[k] * x[k,:] # beginning of page 6 in Liang (2021)
        Q1 = np.sum(R1[i,:]**2.) # end of page 6 in Liang (2021)
        g[i] = Q1 * dt / N # noise term - eq. (10) of Liang [2021]
    
        # Normalization - Relative rate of information transfer (tau)
        sum_transfer = np.sum(np.abs(T[:,i])) # sum of all transfers from the drivers to the target variable x_i
        noise = 0.5 * g[i] / C[i,i] # noise contribution - end of page 8 in Liang (2021)
        Z = sum_transfer + np.abs(noise) # normalizer (eq. (20) of Liang [2021]) - the self-influence (dH1*/dt) is included in sum_transfer
        if np.isfinite(Z) and Z > 0:
            tau[:,i] = 100. * T[:,i] / Z # relative rate of information transfer tau(j->i) - eq. (19) of Liang [2021]
        else:
            tau[:,i] = np.nan
    
    ################
    # 4. Bootstrap #
    ################
    
    # Initialize bootstrapped T and tau
    boot_T = np.full((n_iter,nvar,nvar),np.nan)
    boot_tau = np.full((n_iter,nvar,nvar),np.nan)
        
    # Loop over bootstrap realizations
    n_valid = 0
    for it in np.arange(n_iter):

        # Resample x and dx/dt
        index = np.arange(N)
        boot_index = np.random.choice(index,N,replace=True) # resample index
        boot_x = np.zeros((nvar,N))
        boot_dx = np.zeros((nvar,N))
        for t in np.arange(N):
            boot_x[:,t] = x[:,boot_index[t]] # x corresponding to resampled index
            boot_dx[:,t] = dx[:,boot_index[t]] # dx/dt corresponding to resampled index
        
        # Compute covariances based on resampled variables
        boot_X = boot_x - np.mean(boot_x,axis=1,keepdims=True)
        boot_DX = boot_dx - np.mean(boot_dx,axis=1,keepdims=True)
        boot_C = boot_X @ boot_X.T / (N - 1)
        boot_dC = boot_X @ boot_DX.T / (N - 1)
        
        # Check that variances are not 0 or negative (not to have any division by 0)
        if np.any(np.diag(boot_C) <= 0):
            continue
        
        # Compute C inverse
        if not np.isfinite(np.linalg.cond(boot_C)) or np.linalg.cond(boot_C) > 1e12: # check whether the bootstrap realization produces a singular covariance matrix
            continue
        boot_C_inv = np.linalg.inv(boot_C)
        
        # Compute absolute / relative rates of information transfer and noise terms based on resampled variables
        boot_g = np.zeros(nvar)
        boot_R1 = np.zeros((nvar,N))
        for i in np.arange(nvar):
            a1k = boot_C_inv @ boot_dC[:,i]
            
            for j in np.arange(nvar):
                boot_T[it,j,i] = a1k[j] * boot_C[i,j] / boot_C[i,i]
            
            f1 = np.mean(boot_dx[i,:])
            for k in np.arange(nvar):
                f1 = f1 - a1k[k] * np.mean(boot_x[k,:])
            boot_R1[i,:] = boot_dx[i,:] - f1
            for k in np.arange(nvar):
                boot_R1[i,:] = boot_R1[i,:] - a1k[k] * boot_x[k,:]
            Q1 = np.sum(boot_R1[i,:]**2.)
            boot_g[i] = Q1 * dt / N
            
            sum_transfer = np.sum(np.abs(boot_T[it,:,i]))
            noise = 0.5 * boot_g[i] / boot_C[i,i]
            Z = sum_transfer + np.abs(noise)
            if np.isfinite(Z) and Z > 0:
                boot_tau[it,:,i] = 100. * boot_T[it,:,i] / Z
            else:
                boot_tau[it,:,i] = np.nan
        
        # Count number of valid bootstrap realizations
        if np.isfinite(boot_T[it]).all() and np.isfinite(boot_tau[it]).all():
            n_valid = n_valid + 1

    #####################
    # 5. Compute errors #
    #####################

    # Compute error in T and tau (standard deviation of boostraped values)
    error_T = np.full((nvar,nvar),np.nan)
    error_tau = np.full((nvar,nvar),np.nan)
    if n_valid >= 0.8 * n_iter: # need at least 80% of valid bootstrap realizations for computing the errors
        error_T = np.nanstd(boot_T,axis=0,ddof=1)
        error_tau = np.nanstd(boot_tau,axis=0,ddof=1)
    else:
        error_T[:] = np.nan
        error_tau[:] = np.nan
        
    #####################
    # 6. Return outputs #
    #####################
    
    # Return result of function
    return T,tau,error_T,error_tau