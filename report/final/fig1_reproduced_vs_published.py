# Figure 1 of the final report. Values copied from results/results.md (ViT-S/16, seeds 0-2). Run from the repo root.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# results/results.md (seeds 0-2): (name, ours mean, sd, paper)
chest=[("MaRS",94.00,0.10,94.00),("Mahalanobis++",93.09,0,93.09),("PCA residual",92.90,0,92.90),("Deep kNN",90.55,0,90.55),
       ("OCSVM",91.80,0,91.80),("AE",92.32,0.40,92.73),("MSP = ODIN",73.12,14.22,71.63),("ViM",52.29,22.29,59.26)]
derma=[("MaRS",56.27,1.32,59.24),("Mahalanobis++",57.24,0,57.24),("PCA residual",57.25,0,57.25),("Deep kNN",57.42,0,57.42),
       ("OCSVM",49.27,0,49.27),("AE",48.24,1.63,50.90),("MSP",49.00,0.54,48.99),("ODIN",54.56,1.10,55.20),("ViM",52.59,2.10,58.43)]
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"font.size":15})
fig,ax=plt.subplots(figsize=(6.2,5.6))
ax.plot([25,100],[25,100],"--",color="#444444",lw=1.4,zorder=1,label="reproduced = published")
for data,c,m,lab in ((chest,"#1f4e9c","o","Chest X-ray"),(derma,"#c2410c","s","Dermatoscopy")):
    x=[d[3] for d in data]; y=[d[1] for d in data]; e=[d[2] for d in data]
    ax.errorbar(x,y,yerr=e,fmt=m,ms=8,color=c,ecolor=c,elinewidth=2,capsize=4,mec="black",mew=0.6,label=lab,zorder=3)
for name,y,dx,dy in (("MaRS",94.00,-1,1.6),("MSP = ODIN",73.12,1.8,-0.5),("ViM",52.29,1.5,-3.5)):
    pass
ax.annotate("MaRS (chest)",(94.00,94.00),xytext=(76,97),fontsize=14,arrowprops=dict(arrowstyle="-",color="#333",lw=1.2))
ax.annotate("MSP = ODIN (chest)",(71.63,73.12),xytext=(74,65),fontsize=14,arrowprops=dict(arrowstyle="-",color="#333",lw=1.2))
ax.annotate("ViM (chest)",(59.26,52.29),xytext=(64,38),fontsize=14,arrowprops=dict(arrowstyle="-",color="#333",lw=1.2))
ax.annotate("MaRS (dermatoscopy)",(59.24,56.27),xytext=(62,49),fontsize=14,arrowprops=dict(arrowstyle="-",color="#333",lw=1.2))
ax.set_xlim(44,98); ax.set_ylim(28,100)
ax.set_xlabel("AUROC published in the paper (%)"); ax.set_ylabel("AUROC reproduced, mean of seeds 0–2 (%)")
ax.grid(alpha=.35); ax.legend(loc="upper left",frameon=False,fontsize=15)
for s in ("top","right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("report/final/fig1_reproduced_vs_published.png",dpi=250)
