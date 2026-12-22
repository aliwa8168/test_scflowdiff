"""Joint UMAP per target from locked donor-by-state PCA scores, independent of evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from importlib.metadata import version

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import umap
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[3]
ORDER = ["scPopFlow","MultiVI","JAMIE","multiDGD","scPair","scDAU","scDiffusion-X"]
TITLES = {"atac":"RNA → ATAC", "rna":"ATAC → RNA"}
COLORS = {
 "CD4_Helper":"#1E65A5","CD4_Naïve":"#6DA8D8","CD4_Tcm":"#F28A21","CD4_Treg":"#E3B122",
 "CD8_CTL":"#228554","CD8_Naïve":"#8FC74B","CD8_Tem":"#D33F46","DC":"#FA949A",
 "HSPC":"#8255A3","NKT":"#B99ADA","NKbright":"#90563D","Naïve_B":"#BD8268",
 "Plasma":"#D852AB","Prolif.T":"#F09DC8","Swit.Bm":"#737E89","Transit.NK":"#A6ABAC",
 "cMono":"#9B9805","immature_T":"#C7BB68","intMono":"#058C9B","pDC":"#70CED7","γδT2":"#49B295"
}
def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(path.read_text())

def load(run,models,m):
    anchor = None
    arrays,checks = [],{}
    for name in models:
        root = ROOT/"output"/name/"scheme1"/run
        proof = read(root/"verified.json")["files"]
        key = "translation/"+m+"_rep0_pca.npz"
        for k in [key,"protocol.json"]:
            if digest(root/k)!=proof[k]:
                raise ValueError("File changed "+str(root/k))
        protocol = read(root/"protocol.json")
        if protocol["inference_seeds"][0]!=42 or protocol["metric_scope"]!="unsampled_donor_state":
            raise ValueError("Expected first replicate of unsampled group evaluation")
        ref = (protocol["reference"][m],protocol["suite"],protocol["inputs"])
        checks[name] = proof[key]
        with np.load(root/key,allow_pickle=False) as data:
            current = {k:data[k] for k in ("real","donor_index","state_index","n","states")}
            pred = data["pred"]
        if anchor is None:
            anchor,identity = current,ref
            arrays.append(anchor["real"])
        if identity!=ref or any(not np.array_equal(anchor[k],v) for k,v in current.items()):
            raise ValueError("Different joint reference or group order for "+name)
        if pred.shape!=(1142,50) or np.min(current["n"])<20:
            raise ValueError("Unexpected group coverage")
        arrays.append(pred)
    features = np.concatenate(arrays)
    if not np.isfinite(features).all():
        raise ValueError("Invalid inputs")
    return anchor,features,checks

def render(dest,models,coords,states,indices,stem):
    mpl.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"svg.fonttype":"none",
                         "axes.unicode_minus":False,"figure.facecolor":"white"})
    names = ["Observed",*models]
    n = len(names)
    used = [x for x in COLORS if x in set(states[indices])]
    if set(used)!=set(states[indices]):
        raise ValueError("Missing cell-state colour")
    width = max(10.8,n*2.1)
    height = 7.5
    fig = plt.figure(figsize=(width,height))
    left,right = .028,.984
    w = (right-left)/n
    ink = "#172D42"
    fig.text(left,.95,"CIMA",color="#08687D",weight="bold",fontsize=14,va="center")
    fig.text(left+0.82/width,.95,"Cross-modal translation",color=ink,weight="bold",fontsize=14,va="center")
    fig.text(right,.95,"78 donors    /    1,142 donor–state profiles per panel",
             color="#475C70",fontsize=9,ha="right",va="center")
    order = np.random.default_rng(42).permutation(len(indices))
    color = [COLORS[k] for k in states[indices[order]]]
    for m,y,shade in [("atac",.882,"#E5F2F0"),("rna",.510,"#F9EDDB")]:
        fig.add_artist(Rectangle((left,y-.021),right-left,.042,transform=fig.transFigure,
                                 facecolor=shade,edgecolor="none"))
        fig.text(left+.009,y,TITLES[m],color=ink,fontsize=11,weight="bold",va="center")
        fig.text(right-.008,y,"Shared UMAP",color="#425463",fontsize=8.5,ha="right",va="center")
        xy = coords[m]
        lo,hi = xy.min((0,1)), xy.max((0,1))
        center = (lo+hi)/2
        half = (hi-lo).max()*.556
        for j,label in enumerate(names):
            a = fig.add_axes((left+j*w+.002,y-.337,w-.004,.261))
            if j:
                fig.add_artist(Line2D([left+j*w]*2,[y-.325,y-.043],lw=.6,ls=(0,(3,4)),
                                       color="#D3DDE4",transform=fig.transFigure))
            pts = xy[j,order]
            a.scatter(*pts.T,s=4.6,alpha=.82,c=color,linewidths=0,rasterized=False)
            a.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half))
            a.set_aspect("equal",adjustable="box")
            a.axis("off")
            fig.text(left+(j+.5)*w,y-.051,label,va="center",ha="center",fontsize=9.3,
                     weight="bold",color=ink)
    handles = [Line2D([],[],color=COLORS[k],linestyle="none",marker="o",ms=5.3,
                      markeredgewidth=0,label=k.replace("_"," ")) for k in used]
    fig.legend(handles=handles,ncol=10 if width>13 else 7,loc="lower center",frameon=False,
               fontsize=8.3,handletextpad=.35,columnspacing=1.1,handlelength=.75,
               bbox_to_anchor=(.50,.070),labelspacing=.62,borderaxespad=0)
    fig.text(.50,.026,"Each point represents one donor and one cell state with at least 20 cells.  "
             "Coordinates are shared within each row.",ha="center",fontsize=8,color="#4E6172")
    for ext in ["png","pdf","svg"]:
        fig.savefig(dest/(stem+"."+ext),dpi=320)
    plt.close(fig)

def main(run,count,init):
    models = ORDER[:count]
    dest = ROOT/"output/summary/scheme1"/run/("umap_"+str(count)+("_pca" if init=="pca" else ""))
    dest.mkdir(parents=True,exist_ok=True)
    config = dict(n_neighbors=30,n_components=2,min_dist=.35,metric="euclidean",random_state=42,
                  n_jobs=1,init=init,compatibility_layout=True)
    coords,inputs,components = {},{},{}
    rows = []
    for m in TITLES:
        anchor,X,inputs[m] = load(run,models,m)
        print(m,X.shape,"joint embedding",flush=True)
        if coords:
            for k in ("states","state_index","donor_index","n"):
                if not np.array_equal(previous[k],anchor[k]):
                    raise ValueError("Mismatched direction groups")
        previous = anchor
        estimator = umap.UMAP(**config)
        z = estimator.fit_transform(X)
        count_cc,assignment = connected_components(estimator.graph_,directed=False)
        components[m] = {"count":int(count_cc),"sizes":sorted(np.bincount(assignment).tolist(),reverse=True)}
        print(m,"connected components",count_cc,flush=True)
        if not np.isfinite(z).all():
            raise ValueError("Non-finite UMAP coordinates")
        coords[m] = z.reshape(len(models)+1,-1,2)
        state = anchor["states"][anchor["state_index"]]
        for name,part in zip(["Observed",*models],coords[m]):
            rows.extend((m,name,i,state[i],anchor["n"][i],x,y) for i,(x,y) in enumerate(part))
    with open(dest/"coordinates.tsv","w",newline="",encoding="utf-8") as f:
        w = csv.writer(f,delimiter="\t")
        w.writerow(["target","model","group_index","state","n_cells","umap1","umap2"])
        w.writerows(rows)
    render(dest,models,coords,anchor["states"],anchor["state_index"],"translation_umap")
    record = dict(run=run,models=models,rows=len(rows),inputs=inputs,code=digest(__file__),
                  parameters=config,connected_components=components,display_replicate=0,
                  versions={m:version(m) for m in ["numpy","umap-learn","matplotlib","scikit-learn"]})
    (dest/"manifest.json").write_text(json.dumps(record,indent=2))
    print("Rendered",dest,flush=True)

if __name__=="__main__":
    import re
    cli = argparse.ArgumentParser()
    cli.add_argument("run")
    cli.add_argument("count",type=int,choices=range(1,len(ORDER)+1))
    cli.add_argument("init",choices=["pca","spectral"],default="pca",nargs="?")
    args = cli.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+",args.run):
        cli.error("Invalid run")
    main(args.run,args.count,args.init)
