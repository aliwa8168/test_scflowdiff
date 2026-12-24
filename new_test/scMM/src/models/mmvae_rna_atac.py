#RNA-ATAC multi-modal model specification
import os
from pathlib import Path
from tempfile import mkdtemp

import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from numpy import sqrt, prod
from torch.utils.data import DataLoader

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.cm as cm
import matplotlib.colors
from scipy.stats import pearsonr
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import pandas as pd
from scipy.io import mmwrite, mmread
from scipy.sparse import csr_matrix

from vis import plot_embeddings, plot_kls_df, embed_umap
from .mmvae import MMVAE
from .vae_rna import RNA
from .vae_atac import ATAC

scale_factor = 10000
modal = ['r', 'm']

class RNA_ATAC(MMVAE):
    def __init__(self, params):
        prior = dist.Laplace
        super(RNA_ATAC, self).__init__(prior, params, RNA, ATAC)
        grad = {'requires_grad': params.learn_prior}
        self._pz_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, params.latent_dim), requires_grad=False),  # mu
            nn.Parameter(torch.zeros(1, params.latent_dim), **grad)  # logvar
        ])
        self.vaes[0].llik_scaling = prod(self.vaes[1].dataSize) / prod(self.vaes[0].dataSize) \
            if params.llik_scaling == 0 else params.llik_scaling
        self.modelName = 'rna-atac'

    @property
    def pz_params(self):
        return self._pz_params[0], F.softmax(self._pz_params[1], dim=1) * self._pz_params[1].size(-1) 

    def getDataLoaders(self, datasets, batch_size, shuffle, drop_last, device='cuda'):
        from torchnet.dataset import TensorDataset
        datasets_rna_atac = TensorDataset(datasets)

        kwargs = {'num_workers': 2, 'pin_memory': True} if device == 'cuda' else {}
        dataloader = DataLoader(datasets_rna_atac, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, **kwargs) #Shuffle here
        
        return dataloader
    
    def forward(self, x):
        qz_xs, zss = [], []
        read_counts = []
        # initialise cross-modal matrix
        px_zs = [[None for _ in range(len(self.vaes))] for _ in range(len(self.vaes))]
        for m, vae in enumerate(self.vaes):
            read_counts.append(x[m+2])
            qz_x, px_z, zs = vae(x[m], read_counts[m])
            qz_xs.append(qz_x)
            zss.append(zs)
            px_zs[m][m] = px_z  # fill-in diagonal
        for e, zs in enumerate(zss):
            for d, vae in enumerate(self.vaes):
                if e != d:  # fill-in off-diagonal
                    if d == 0:
                        r, p = vae.dec(zs)
                        r = r / scale_factor * read_counts[d]
                        px_zs[e][d] = vae.px_z(r, p)
                    else:
                        r, p, g = vae.dec(zs)
                        r = r / scale_factor * read_counts[d]
                        px_zs[e][d] = vae.px_z(r, p, g)

        return qz_xs, px_zs, zss

    def reconstruct(self, data, train_test, runPath, sampling=False, N=1):
        if not sampling:
            recons_mat = super(RNA_ATAC, self).reconstruct(data)
            for r, recons_list in enumerate(recons_mat):
                for o, recon in enumerate(recons_list):
                    _data = data[r].cpu()
                    recon = recon.squeeze(0).cpu().detach().numpy()                    
                    recon = csr_matrix(recon)
                    mmwrite('{}/{}_recon_{}x{}.mtx'.format(runPath, train_test, modal[r], modal[o]), recon)
        else:
            for n in range(N):
                recons_mat = super(RNA_ATAC, self).reconstruct_sample(data)
                for r, recons_list in enumerate(recons_mat):
                    for o, recon in enumerate(recons_list):
                        _data = data[r].cpu()
                        recon = recon.squeeze(0).cpu().detach().numpy()
                        recon = csr_matrix(recon)
                        mmwrite('{}/{}_recon_{}x{}.mtx'.format(runPath, train_test, modal[r], modal[o]), recon)
    
    def predict(self, data, sampling=False, N=1):
        if not sampling:
            recons_mat = super(RNA_ATAC, self).reconstruct(data)
        else:
            recons_mat = super(RNA_ATAC, self).reconstruct_sample(data)
        return(recons_mat)    

    def analyse(self, data, runPath, epoch, K=1):
        zemb, zsl, kls_df = super(RNA_ATAC, self).analyse(data, K=K)
        labels = ['Prior', *[vae.modelName.lower() for vae in self.vaes]]
        plot_embeddings(zemb, zsl, labels, '{}/emb_umap_{:03d}.png'.format(runPath, epoch))
        plot_kls_df(kls_df, '{}/kl_distance_{:03d}.png'.format(runPath, epoch), yscale='log')
    
    
    def get_latent(self, data, train_test, runPath, sampling=False):
        lats = super(RNA_ATAC, self).latents(data, sampling)
        for m,lat in enumerate(lats):
            lat = lat.cpu().detach().numpy()
            lat = pd.DataFrame(lat)
            lat.to_csv('{}/lat_{}_{}.csv'.format(runPath, train_test, modal[m]))
        
        mean_lats = sum(lats)/len(lats)
        mean_lats = mean_lats.cpu().detach().numpy()
        mean_lats = pd.DataFrame(mean_lats)
        mean_lats.to_csv('{}/lat_{}_mean.csv'.format(runPath,train_test))
        
    
    def plot_klds(self, data, runPath):
        kls_df = super(RNA_ATAC, self).kls_df(data)
        plot_kls_df(kls_df, '{}/kl_distance.png'.format(runPath), yscale='linear')
    
    def traverse(self, runPath):
        traverse_path = runPath + '/traverse'
        traverse_dir = Path(traverse_path)
        traverse_dir.mkdir(parents=True, exist_ok=True)

        mu = self._pz_params[0].cpu().detach().numpy()
        var = torch.exp(self._pz_params[1]).cpu().detach().numpy()
        sd = np.sqrt(var)
        strt = -10
        stp = 10
        for i in range(strt,stp):
            adj_mu = mu + sd * 0.5 * i
            adj = adj_mu if i == -10 else np.vstack([adj,adj_mu])
        
        mu_ = np.tile(mu,(len(range(strt,stp)),1))

        #traverse_list = []
        for i in range(self.params.latent_dim):
            adj_dim = adj[:,i]
            traverse = np.copy(mu_)
            traverse[:,i] = np.copy(adj_dim)
            
            adj_dim = pd.DataFrame(adj_dim)
            adj_dim.to_csv(traverse_path + '/traverse_dim{}.csv'.format(i+1)) #from python to R index 

            zs = torch.from_numpy(traverse).to(device)
            px_zs = []
            for m, vae in enumerate(self.vaes):
                px_z = vae.px_z(*vae.dec(zs))
                px_zs.append(px_z)  
            r_traverse = px_zs[0].mean.cpu().detach().numpy()
            p_traverse = px_zs[1].mean.cpu().detach().numpy()
            
            r_traverse = pd.DataFrame(r_traverse.numpy())
            r_traverse.to_csv(traverse_path + '/rna_traverse_dim{}.csv'.format(i+1))
            
            p_traverse = pd.DataFrame(p_traverse.numpy())
            p_traverse.to_csv(traverse_path + '/atac_traverse_dim{}.csv'.format(i+1))


def count_model(dims):
    from types import SimpleNamespace
    params = SimpleNamespace(r_dim=dims[0], p_dim=dims[1], num_hidden_layers=3,
                             r_hidden_dim=500, p_hidden_dim=100, latent_dim=10,
                             learn_prior=True, llik_scaling=1.)
    return RNA_ATAC(params).cuda()


def fit(train, val, axes, path, smoke):
    from objectives import m_elbo_naive_warmup
    net = count_model([x.shape[1] for x in train])
    with torch.no_grad():
        for i, vae in enumerate(net.vaes):
            dec = vae.dec
            dec.fc31.bias.zero_()
            rate = train.bias(i).sigmoid()
            if i:
                # ZINB marginal mean includes (1-gate).
                dec.fc33.bias.fill_(float(np.log(.1/.9)))
                rate = rate / .9
            dec.fc32.bias.copy_(torch.logit(rate))
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, amsgrad=True)
    from main import DevSelection
    batch, epochs = 64, 1 if smoke else 100
    warmup = 0 if smoke else 50
    selector = DevSelection(epochs, 1, 10, warmup)
    before = [v.dec.fc32.bias.detach().clone() for v in net.vaes]
    prior = net._pz_params[1].detach().clone()

    def pass_loss(split, update, beta):
        net.train(update)
        order = np.arange(split[0].shape[0])
        if update:
            np.random.shuffle(order)
        total = 0.
        with torch.set_grad_enabled(update):
            for j in range(0,len(order),batch):
                rows = order[j:j+batch]
                x = [torch.from_numpy(a[rows].toarray()).cuda() for a in split]
                x += [torch.from_numpy(d[rows,None]).cuda() for d in split.depth]
                loss = -m_elbo_naive_warmup(net,x,beta)/len(rows)
                if not torch.isfinite(loss):
                    raise FloatingPointError("scMM ELBO")
                if update:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                total += float(loss.detach())*len(rows)
        return total/len(order)

    for epoch in range(1, epochs+1):
        beta = min((epoch-1)/warmup, 1.) if warmup else 1.
        loss = pass_loss(train, True, beta)
        print(epoch, "train negative ELBO", loss, "beta", beta, flush=True)
        if epoch <= warmup:
            continue
        # The ELBO samples latent variables. Use common draws without touching
        # the training random stream or comparing differently weighted ELBOs.
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(42)
            dev = pass_loss(val, False, 1.)
        if selector.observe(net, epoch, dev):
            break
    selected = selector.restore(net)
    assert not torch.equal(prior,net._pz_params[1])
    assert all(not torch.equal(b,v.dec.fc32.bias) for b,v in zip(before,net.vaes))
    assert all(torch.isfinite(p).all() for p in net.parameters())
    torch.save(net.state_dict(),path/"scmm.pt")
    return dict(epochs=selected["run"],batch=batch,likelihood=["NB","ZINB"],
                hidden=[500,100],layers=3,latent=10,learn_prior=True,lr=1e-4,
                amsgrad=True,warmup=warmup,validation=selected)


def load(path,axes):
    net = count_model([len(axes[m]) for m in ("rna","atac")])
    net.load_state_dict(torch.load(path/"scmm.pt",map_location="cpu",weights_only=True))
    net.eval()

    @torch.no_grad()
    def predict(i,x,source_depth):
        z,_ = net.vaes[i].enc(torch.from_numpy(x.toarray()).float().cuda())
        target = net.vaes[1-i]
        # Use the marginal mean, including the ATAC zero gate, at unit exposure.
        return (target.px_z(*target.dec(z)).mean / scale_factor).cpu().numpy()
    return predict
