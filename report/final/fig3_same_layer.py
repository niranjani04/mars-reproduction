# Figure 3 of the final report. Values copied from results/contribution/samelayer.md. Run from the repo root.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# values from results/contribution/samelayer.md (layers 0..11)
D={
"Chest X-ray (covariate)":(
 [76.30,95.64,97.05,98.84,98.96,99.13,99.25,98.61,98.74,98.51,97.87,94.00],
 [94.13,94.28,93.88,94.10,93.99,94.16,94.56,94.24,94.43,94.28,94.09,94.00],
 [83.12,95.95,97.06,98.91,98.97,99.08,99.06,98.36,98.77,98.45,97.87,93.09]),
"Dermatoscopy (semantic)":(
 [36.39,54.07,58.78,64.58,58.23,63.55,58.30,62.07,60.25,63.32,60.62,56.27],
 [52.33,53.58,53.80,55.01,55.34,57.04,56.65,57.68,57.57,58.04,58.03,56.27],
 [39.91,62.27,67.33,70.92,65.73,69.90,67.18,63.72,61.02,60.52,58.32,57.24]),
"MIDOG covariate":(
 [94.62,97.08,98.66,99.35,98.23,99.23,98.67,97.91,97.33,95.78,94.38,93.25],
 [93.63,92.28,93.50,93.10,93.97,93.57,93.76,93.10,93.20,92.44,93.08,93.25],
 [98.82,98.94,99.32,99.59,99.82,99.68,99.54,98.11,96.95,95.60,93.89,92.56]),
"MIDOG near-OOD":(
 [74.70,85.90,89.55,89.43,90.34,89.84,89.68,87.56,87.99,86.79,85.50,82.55],
 [81.63,82.33,83.40,82.52,83.87,83.74,83.33,82.81,82.68,82.42,82.98,82.55],
 [81.75,88.50,90.66,91.11,91.23,90.89,90.05,88.71,87.67,86.89,85.27,83.80]),
}
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"font.size":10})
fig,axs=plt.subplots(1,4,figsize=(12,3.0))
L=list(range(12))
for ax,(t,(s,c,m)) in zip(axs,D.items()):
    ax.plot(L,m,"-o",ms=3,color="#555555",label="Mahalanobis++")
    ax.plot(L,c,"-o",ms=3,color="#9ecae1",label="MaRS, cross-layer (authors' code)")
    ax.plot(L,s,"-o",ms=3,color="#2b6cb0",lw=2,label="MaRS, same-layer (ours)")
    ax.set_title(t); ax.set_xticks(L[::2]); ax.set_xlabel("input layer"); ax.grid(alpha=.3)
    lo=min(min(s[1:]),min(m[1:]),min(c))-2; ax.set_ylim(lo,max(max(s),max(m))+1)
axs[0].set_ylabel("AUROC (%)")
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.04))
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig("report/final/fig3_same_layer.png",dpi=250)
