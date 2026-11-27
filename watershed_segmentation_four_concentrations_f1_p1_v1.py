# -*- coding: utf-8 -*-
"""
Created on Tue Nov  3 08:42:54 2026

@author: cre10128
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import re
from natsort import natsorted   
from scipy.stats import  lognorm
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import LogLocator, AutoLocator, NullLocator, ScalarFormatter

import skimage as ski
from scipy import ndimage as ndi
from skimage import io, util, data, exposure, color
from skimage.filters import difference_of_gaussians, threshold_li
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import label, regionprops
from skimage.color import label2rgb
from skimage import feature
from skimage.morphology import remove_small_holes

from skimage.filters import threshold_otsu, threshold_niblack, threshold_sauvola
from skimage.morphology import reconstruction


########################### prepare figure ##################################
from matplotlib import rc
rc('font',**{'family':'serif','serif':['Computer Modern']})
rc('text', usetex=True)
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath,amssymb}'

plt.rcParams.update({
    'figure.dpi': 300,
    'font.size': 6,
    'axes.labelsize': 8,
    'axes.linewidth' : 0.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'xtick.minor.top': True,
    'ytick.minor.right': True,
    'xtick.minor.ndivs' : 5,
    'ytick.minor.ndivs' : 5,
    'ytick.right': True,
    'xtick.top': True,
    'xtick.major.pad' : 3,
    'ytick.major.pad' : 3,
    'xtick.major.width' : 0.5,
    'ytick.major.width' : 0.5,
    'xtick.minor.width' : 0.5,
    'ytick.minor.width' : 0.5
    
    
})

# ############# create figure 
fig = plt.figure(figsize=(5.5, 2), dpi=500)#, sharex=True, sharey=True)

gs = gridspec.GridSpec(1, 2, wspace=0.2, width_ratios=[0.5, 0.5]) #, hspace=0.1)   ## main gridspec


gs1 = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 0], wspace=0.05, hspace=0.4)  

# gs2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.1, hspace=0.2, width_ratios=[0.1, 0.9])  

ax_dist = fig.add_subplot(gs[0, 1])

axins = ax_dist.inset_axes([0.6, 0.55, 0.35, 0.35])

axins.set_xlabel(r'$c $ [wt\%]')
axins.set_ylabel(r'$\langle d \rangle$ [µm]')
axins.yaxis.set_minor_locator(LogLocator(base=10.0, subs='all', numticks=0))
axins.xaxis.set_minor_locator(LogLocator(base=10.0, subs='all', numticks=0))

########### load images and read 

# fp = r"E:\Semester 5\Experiments\confocal\microgel_concentration_variation_FITC\concentrations\same_size"
fp = r'E:\Semester 5\Experiments\confocal\microgel_concentration_variation_FITC\concentrations\raw\preprocessed'
dat_files = sorted([f for f in os.listdir(fp) if f.endswith('.tif')])
dat_files = natsorted(dat_files) #sorting files in natural order :)

#### colormap
min_val, max_val = 0.1, 1

cmap = plt.colormaps['viridis_r']
colors = cmap(np.linspace(min_val, max_val, len(dat_files)))

###colorbar
norm_color = Normalize(vmin=0.05, vmax=1.25)
sm_color = ScalarMappable(cmap=cmap, norm=norm_color)


axs = []
wtpcs = []
diams = []
stedvs = []
x = np.linspace(0, 15, 200)

max_radius = [13.392/2, 10.4888/2, 8.10/2, 5.597/2] ### these are obtained by measuring the biggest particle on imageJ --in microns 
eq_microns = [4.9, 8.3079, 16.6320, 16.6320] ### these are the scale bar obtained from the microscope pixel to micron equivalence pixels/micron

### parameters obtained from trial-error "optimization"... for this set of images
best_threshold_for_remove_holes = [50, 100, 700, 200]
disk_best = [1, 1, 3, 3]

for i, (filename) in enumerate(dat_files):
    filepath = os.path.join(fp, filename)
    
    ### create axis
    axs.append(i)
    if i <= len(dat_files)/2 - 1:
        axs[i] =  fig.add_subplot(gs1[0, i]) 
    else : 
        axs[i] =  fig.add_subplot(gs1[1, i-2]) 
    
    axs[i].get_xaxis().set_visible(False)
    axs[i].get_yaxis().set_visible(False)

    for spine in axs[i].spines.values():
        spine.set_edgecolor(colors[i])
        spine.set_linewidth(2)
        
    ### get concentration of sample
    match = re.search(r'Mg_(\d+)_', filename)  
    if match:
        num_str = match.group(1)
        wt_percent = int(num_str) / 100  # Convert to float wt%
    print(f'\n  # # # # Processing image for: {wt_percent:.2f} wt % # # # # \n')
    
    ### load image
    sample = ski.io.imread(filepath)

    im = util.img_as_float(sample) #### use image as float...
    # axs[i].imshow(im, cmap=plt.cm.gray)
    axs[i].set_title(fr'$c =$ {wt_percent:.2f} wt \%')
    
    ### Difference of Gaussians 
    filtered_image = difference_of_gaussians(im, low_sigma=1, high_sigma=20) ### increased the high sigma of the blur
    # axs[i].imshow(filtered_image, cmap=plt.cm.gray)
    
    ### Enhanced edges
    enhanced_edges = exposure.equalize_hist(filtered_image)
    # edges = ski.feature.canny(filtered_image, sigma=1)### learned it from yt tutorial of Stéfan van der Walt (2017): https://www.youtube.com/watch?v=STnoJ3YCWus
    # axs[i].imshow(edges, cmap=plt.cm.gray)
    
    #### apply threshold to get binary image
    thresh = threshold_li(enhanced_edges)
  
    binary_objects = enhanced_edges > thresh
    # axs[i].imshow(binary_objects, cmap=plt.cm.gray)
    
    #### close circles holes
    footprint = ski.morphology.disk(disk_best[i])
    closed = ski.morphology.closing(binary_objects, footprint)
    # axs[i].imshow(closed, cmap=plt.cm.gray)
    
    ### fill holes
    ### remove holes (suggested by the google ai :c )
    cleaned_mask = remove_small_holes(closed, area_threshold=best_threshold_for_remove_holes[i])
    axs[i].imshow(cleaned_mask, cmap=plt.cm.gray)
    
    
    ### watershed segmentation
    # apply on binary images if threshold used
    distance = ndi.distance_transform_edt(cleaned_mask)
    minimal_lengthscale_detectable = eq_microns[i]*0.8
    coords = peak_local_max(distance, min_distance=16, labels=cleaned_mask) ### min distance is the minimum lengthscale that can be detected
    mask = np.zeros(distance.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndi.label(mask)
    labels = watershed(-distance, markers, mask=cleaned_mask)
    
    mask = np.zeros(distance.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndi.label(mask)
    labels = watershed(-distance, markers, mask=binary_objects)
        
    valid_centers_x = []
    valid_centers_y = []
    valid_radii = []

    for region in regionprops(labels):
        # Calculate equivalent radius: area = pi * r^2  =>  r = sqrt(area / pi)
        radius = np.sqrt(region.area / np.pi)
        
        # Filter out regions that don't match the target radius size (8 to 52 pixels)
        if eq_microns[i] * 0.8 <= radius <= max_radius[i] * eq_microns[i] + 100: 
        # if 8 <= radius <= max_r[i]: 
            cy, cx = region.centroid
            valid_centers_x.append(cx)
            valid_centers_y.append(cy)
            valid_radii.append(radius)
        
    labels_overlay = label2rgb(labels, image=binary_objects, bg_label=0)

    axs[i].imshow(labels_overlay)

    axs[i].imshow(filtered_image, cmap=plt.cm.gray)

    for cx, cy, r in zip(valid_centers_x, valid_centers_y, valid_radii):
        circle = plt.Circle((cx, cy), r, color='red', fill=False, linewidth=0.5, alpha=0.3)
        axs[i].add_patch(circle)
    
    ############ plotting the size distribution
    ## convert radius from pixels to microns!!!
    valid_radii_microns = np.array(valid_radii) / eq_microns[i]
    diameters = 2*valid_radii_microns
    
    ######### lognorm distribution fit 
    shape, loc, scale = lognorm.fit(diameters, floc=0)
    pdf = lognorm.pdf(x, shape, loc, scale)
    
    
    mu = np.log(scale)  # Mean in log-space (unitless, NOT in µm)
    mean_d = np.exp(mu + 0.5 * shape**2)  # Arithmetic mean in µm
    median_d = scale  # Median (geometric mean) in µm
    std_d = np.sqrt((np.exp(shape**2) - 1) * np.exp(2 * mu + shape**2))  # Std dev in µm - #shape is sigma of the corrisponding normal distrb
    
    ax_dist.plot(x, pdf, color=colors[i], linewidth=1)
    
    counts, bins, patches = ax_dist.hist(
        diameters,
        bins='auto', 
        histtype='stepfilled', 
        # bins= 10,# len(radius/10) round up fill=False, histtype="step", stacked=True,
        color=colors[i],
        # stacked=True,
        density=True,
        alpha=0.5,
        # edgecolor='white',
        # label= rf'$c =$ {wt_percent:.2f} wt \%, $\bar{{D}}$ ={mu:.2f} µm, $\sigma$ ={std:.2f} µm' 
    )
    
    axins.scatter(wt_percent, mean_d, color=colors[i], marker='s', s=5)
    wtpcs.append(wt_percent)
    diams.append(mean_d)  
    stedvs.append(std_d)
    
#########  plot settings ############
ax_dist.set_xlabel(r'Diameter [µm]')
ax_dist.set_ylabel(r'$P(d)$ [µm$^{-1}$]')
ax_dist.legend(framealpha=0)
# ax_dist.set_xscale('log')

# ax_dist.set_xlim(0, 12)

axins.set_xscale('log')
axins.set_yscale('log')
axins.yaxis.set_minor_formatter(ScalarFormatter())
axins.set_yticks([3, 5], minor=True)
axins.set_xlim(0.5e-1, 2e0)
axins.set_ylim(2, 10)

### fitting the power law for size vs. concentration
from sklearn.linear_model import LinearRegression
### linear regression to get the slope
reg = LinearRegression(fit_intercept=True)

conc = np.array(wtpcs).reshape(-1, 1)
diam =  (np.array(diams))

conc_log = np.log10(conc)
diam_log = np.log10(diam)

reg.fit(conc_log, diam_log)
r2 = reg.score(conc_log, diam_log)
slope = reg.coef_[0]
intercept = reg.intercept_

x = np.linspace(0.05, 2.5, 50)
power_law = 10**intercept * x**slope

axins.plot(x, power_law, lw=0.5, color='r')
axins.text(x[5], power_law[1], fr"$c^{{{slope:.2f}}}$", color='r')

for i in range(len(diams)):
    axins.errorbar(wtpcs[i], diams[i], yerr=stedvs[i], capsize=1, ecolor='k', lw=0.5, zorder=-10)
    # axins.scatter(wtpcs[i], stedvs[i]/diams[i], color=colors[i], s=6, marker='s')
    
# axins.set_ylabel(r'$\sigma/d$')
# axins.set_ylim(0, 1)
# axins.axhline(0.3, 0, 1, color='k', lw=0.5, ls='--', alpha=0.7)


# fig.savefig(r'E:\Semester 5\documents_produced\paper_repulsive_fillers\figures\microscopy_size_dist.pdf',dpi=300, bbox_inches = "tight")

fig.tight_layout()
plt.show()    



