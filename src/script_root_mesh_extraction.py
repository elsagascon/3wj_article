"""
Meshes generation from confocal images of roots.
-------------------------------------------------

This script aims to reproduce the mesh extraction set on
the notebook root_circular_mesh_extraction.ipynb.
The goal is to extracted for all confocoal images a mesh.
"""

## IMPORTS
import numpy as np
import pandas as pd
from glob import glob
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, ConnectionPatch

from timagetk import SpatialImage, LabelledImage
from timagetk.io import imread
from timagetk.visu.util import get_glasbey
from cellcomplex.property_topomesh.visualization.matplotlib import mpl_draw_topomesh

from mesh_extraction import (img_2d_polygonal_meshing, img_2d_segmentation, 
                                  crop_selection, cortex_unfolding, _mesh_from_gmsh, 
                                  img_2d_triangular_meshing, image_parameters_extraction)

filenames = []
dirname = '../data/data/segmented_tissues/'

for subfolder in glob(dirname+"*/", recursive = True):
    for fic in glob(f'{subfolder}/*.czi'):
        filenames.append(fic[:-4])
print(len(filenames), filenames)

# - Table gathering, for the given confocal images, all parameters defined for mesh extraction.
df = pd.read_excel('../data/data/segmented_tissues/Image_parameters.xlsx', 
                   index_col='File')
Save=True
filenames = [filenames[0]]

for filename in filenames:
    row = df.loc[f'{filename[len(dirname)+11:]}']
    print(row)
    
    center,radius,crop_anchor,crop_width,crop_height,cpl,cpr,crop_anchor2,crop_width2,crop_height2,crop_anchor3,crop_width3,crop_height3,cpl2,cpr2,cpl3,cpr3= image_parameters_extraction(row)
    
    # Slicing : Image voxel selection according to the orientation of the root.
    img = imread(f'{filename}.czi') 

    if row.Reverse:
        img = img[:,(img.shape[1])//2:] 
    else:
        img= img[:, :(img.shape[1])//2]#(img.shape[1])//4:(img.shape[1]*2//3)]#(img.shape[1])//4:(img.shape[1]*2//3)] #(img.shape[1])//2] #(img.shape[1])//4:(img.shape[1]*2//3)] 
    # Root cross section : defining a 2D image
    img_2d = SpatialImage(img.get_array()[:, img.shape[1]//2 ,:],voxelsize=(img.voxelsize[0], img.voxelsize[2]))  
    
    ## A - Cortex Selection 
    voxelsize = img_2d.voxelsize 
    section_extent = img_2d.extent 
    vmax = 40000 if img.dtype == np.uint16 else 128

    figure = plt.figure(figsize=(10, 10))
    figure.gca().imshow(img_2d, 
                        cmap='gray',
                        vmin=0, vmax=vmax,
                        extent=(-voxelsize[1]/2, section_extent[1]-voxelsize[1]/2, 
                                section_extent[0]-voxelsize[0]/2, -voxelsize[0]/2),
                        interpolation='none')

    circle = Circle(center, radius, facecolor='none', edgecolor='r', linewidth=3, zorder=7)
    figure.gca().add_artist(circle)

    if Save :
            name= dirname + "/cortex"
            plt.savefig(name, transparent=False)
            figure.gca().axis('off')
    ## B - Cortex file unfolding & display
    img_2d = cortex_unfolding(img, img_2d, radius, center, row.start_angle)
    voxelsize = img_2d.voxelsize
    cortex_extent = img_2d.extent

    figure = plt.figure(0, figsize=(20, 20))
    figure.clf()
    figure.gca().imshow(img_2d, 
                        cmap='gray',
                        vmin=0, vmax=vmax,
                        extent=(-voxelsize[1]/2, cortex_extent[1]-voxelsize[1]/2, 
                                cortex_extent[0]-voxelsize[0]/2, -voxelsize[0]/2),
                        interpolation='none')

    crop = Rectangle(crop_anchor,crop_width,crop_height,
                    facecolor='none', edgecolor='r', linewidth=3)
    figure.gca().add_artist(crop)
    figure.gca().text(crop_anchor[0]+0.5, crop_anchor[1]+2, '1',
                    bbox=dict(facecolor='red'))

    if isinstance(row.crop2, str):
            crop = Rectangle(crop_anchor2,crop_width2,crop_height2,
                            facecolor='none', edgecolor='r', linewidth=3)
            figure.gca().add_artist(crop)
            figure.gca().text(crop_anchor2[0]+0.5, crop_anchor2[1]+2, '2',  
                            bbox=dict(facecolor='red'))
            cellplate = ConnectionPatch(cpl2, cpr2,"data","data",
                                    arrowstyle="-",
                                    mutation_scale=20,linewidth=3,edgecolor='r' )
            figure.gca().add_artist(cellplate)

            if isinstance(row.crop3, str):
                    crop = Rectangle(crop_anchor3,crop_width3,crop_height3,
                                    facecolor='none', edgecolor='r', linewidth=3)
                    figure.gca().add_artist(crop)
                    figure.gca().text(crop_anchor3[0]+0.5, crop_anchor3[1]+2, '2',  
                                    bbox=dict(facecolor='red'))
                    if isinstance(row.cplate3, str) :
                            cellplate = ConnectionPatch(cpl3, cpr3,"data","data",
                                                    arrowstyle="-",
                                                    mutation_scale=20,linewidth=3,edgecolor='r' )
                            figure.gca().add_artist(cellplate)

    cellplate = ConnectionPatch(cpl, cpr,"data","data",
                                arrowstyle="-",
                                mutation_scale=20,linewidth=3,edgecolor='r' )
    figure.gca().add_artist(cellplate)

    if Save: 
            name = filename + "_cellfiles.tif"
            plt.savefig(name, transparent=True) 

    ## C - Segmentation : Gaussian filters and watershed 
    seg_img_2d = img_2d_segmentation(img_2d,row.sigma,row.hmin)
    
    # Segmented image display 
    seg_img_2d = LabelledImage(seg_img_2d, voxelsize=img_2d.voxelsize)
    glasbey = get_glasbey(seg_img_2d.labels())
    voxelsize = seg_img_2d.voxelsize
    seg_extent = seg_img_2d.extent

    figure = plt.figure(figsize=(20, 20))
    figure.clf()
    figure.gca().imshow(seg_img_2d%256, 
                        cmap=glasbey,
                        vmin=0, vmax=255,
                        extent=(-voxelsize[1]/2, seg_extent[1]-voxelsize[1]/2, 
                                seg_extent[0]-voxelsize[0]/2, -voxelsize[0]/2),
                        interpolation='none')
    sub_seg_img_2d, anchor,width,height = crop_selection(seg_img_2d, cortex_extent, crop_anchor,crop_width,crop_height)
    crop = Rectangle(anchor, width, height,facecolor='none', edgecolor='r', linewidth=3)
    figure.gca().add_artist(crop)

    if Save:
            name = filename[:-4] + "cellsegmented" 
            plt.savefig(name, transparent=False)
            figure.gca().axis('off')
    
    ## D - Crop window : arround the lateral walls of a dividing cell.
    extent = sub_seg_img_2d.extent
    figure = plt.figure(figsize=(20, 20))
    figure.clf()
    figure.gca().imshow(sub_seg_img_2d%256, 
                        cmap=glasbey,
                        vmin=0, vmax=255,
                        extent=(-voxelsize[1]/2, sub_seg_img_2d.extent[1]-voxelsize[1]/2, 
                                sub_seg_img_2d.extent[0]-voxelsize[0]/2, -voxelsize[0]/2),
                        interpolation='none')
    if Save:
            name = filename[:-4] + "cellcrop" 
            plt.savefig(name, transparent=False)
    
    ## E - Polygonal mesh extraction using cellcomplex 
    element_topomesh = img_2d_polygonal_meshing(sub_seg_img_2d,seg_img_2d)
 
    crop_nb = 1
    figure = plt.figure(1, figsize=(20,20))
    figure.clf()

    # - Display the vertices, the edges and the faces
    mpl_draw_topomesh(element_topomesh, figure, 0, color='k', size=40)
    mpl_draw_topomesh(element_topomesh, figure, 1, color='k', alpha=1, linewidth=3)
    mpl_draw_topomesh(element_topomesh, figure, 2, property_name='label', colormap=glasbey, coef=1, value_range=(0,255), alpha=0.33)

    figure.gca().imshow(sub_seg_img_2d % 256, 
                        cmap=glasbey,
                        vmin=0, vmax=255,
                        alpha=0.25,
                        extent=(-voxelsize[1]/2, sub_seg_img_2d.extent[1]+voxelsize[1]/2, 
                                sub_seg_img_2d.extent[0]+voxelsize[0]/2, -voxelsize[0]/2),
                        interpolation='none')

    figure.gca().set_xlim(-5*voxelsize[1], sub_seg_img_2d.extent[1]+5*voxelsize[1])
    figure.gca().set_ylim(sub_seg_img_2d.extent[0]+5*voxelsize[0], -5*voxelsize[0])

    if Save:
            figure.gca().axis('off')
            name = filename + "_griffone" + str(crop_nb) +".png"
            plt.savefig(name, transparent=False)

    ## F- Triangularisation of the edges of the polygonal mesh. 
    topomesh =  img_2d_triangular_meshing(element_topomesh,filename=filename)
    ## Visualisation of the cellcomplex version of the triangularised mesh 
    figure = plt.figure(1, figsize=(20,20))
    figure.clf()

    mpl_draw_topomesh(topomesh, figure, 0, color='r', size=1)
    mpl_draw_topomesh(topomesh, figure, 1, color='r', alpha=1, linewidth=1)

    figure.gca().imshow(seg_img_2d % 256, 
                        cmap=glasbey,
                        vmin=0, vmax=255,
                        alpha=0.,
                        extent=(-voxelsize[1]/2, sub_seg_img_2d.extent[1]-voxelsize[1]/2, 
                                sub_seg_img_2d.extent[0]-voxelsize[0]/2, -voxelsize[0]/2),
                        interpolation='none')

    figure.gca().set_xlim(-5*voxelsize[1], sub_seg_img_2d.extent[1]+5*voxelsize[1])
    figure.gca().set_ylim(sub_seg_img_2d.extent[0]+5*voxelsize[0], -5*voxelsize[0])
    # figure.gca().set_xlim(1/3*sub_seg_img_2d.extent[1], 1/2*sub_seg_img_2d.extent[1]+5*voxelsize[1])
    # figure.gca().set_ylim(sub_seg_img_2d.extent[0]*1/2+5*voxelsize[0], -5*voxelsize[0]+sub_seg_img_2d.extent[0]*1/4)
    if Save:
            figure.gca().axis('off')
            name = filename + "_mesh.pdf"
            plt.savefig(name, transparent=True)