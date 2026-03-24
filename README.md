# Portfolio Optimization with Deep Reinforcement Learning

Machine learning project for AMS 517.

Replication of ["Practical Deep Reinforcement Learning Approach for Stock Trading"](https://arxiv.org/abs/1811.07522) (Liu et al., 2018).

## Overview

This project uses **Deep Deterministic Policy Gradient (DDPG)** to learn a stock trading policy over 30 Dow Jones stocks. The trained agent is compared against two baselines:

- **DJIA buy-and-hold** (equal-weight proxy)
- **Min-variance portfolio allocation** (monthly rebalance)

Evaluation metrics include final portfolio value, annualized return, annualized standard error, and Sharpe ratio.

## Setup

```bash
# Create the conda environment
conda env create -f environment.yml

# Or manually
conda create -n mlportfolioopt python jupyter numpy pandas matplotlib scikit-learn -y
conda activate mlportfolioopt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install yfinance
```

## Usage

Open `main.ipynb` and run all cells. The notebook will:

1. Download DJIA-30 daily prices (2009-2018) via Yahoo Finance
2. Train a DDPG agent on the training period (2009-2015)
3. Backtest on the trading period (2016-2018)
4. Compare against DJIA and min-variance baselines
5. Display a performance summary table and portfolio value plot
