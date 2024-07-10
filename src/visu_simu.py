import os

import numpy as np
import matplotlib.pyplot as plt

from pentagonal_tissue_analysis import vtx_sort_smooth



def plot_tension(param, filtered_field, cell=1,
                 averaging=True, smoothing=True, width=20,
                 show_non_smoothed=True, **kwargs):
    """Geometrical filtering of the tension. 
    
    Parameters
    ----------
        param : dict
            - keys : str
                Name of the tissue geometrical parameters:
                'l1', 'l2', 'angle_j', 'nb_cell', 'cw_thickness', 
                'width_cell', 'corner_radius', 'cell_size_mesh', 
                'length_cell', 'upper_angle', 'lower_angle'.
            - values : float
                The corresponding values of the parameters.
        vtx_all : Iterable(float))
            Contains the vertices (x position, tension value) of 
            the inner surface of the wall for each segment wall.
        width: float
            The width (stand. dev.) of the Gaussian kernel used to 
            filter the signal. Default value is 20.
        cell : int
            Considered cell of the tissue (between 0 and nb_cell). 
            If value is 'None', the tension within the central 
            wall segments will be averaged.
        
    Return
    ------
        None
        
    """
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(15, 10))
    
    length_cell = param['length_cell']
    l2 = param['l2']
    cw_thickness = param['cw_thickness']
    nb_cell = param['nb_cell']
    upper_angle = param['upper_angle']
    lower_angle = param['lower_angle']
    
    if cell is None:
        cwalls = range(1, (nb_cell-2)*2+1)
    elif cell >= nb_cell-1 :
        cwalls = [(nb_cell-2)*2, (nb_cell-2)*2+1]
    else:
        cwalls = [int(cell*2), int(cell*2+1)]
    
    filtered_pos, filtered_val, x, y = vtx_sort_smooth(param, filtered_field, cwalls, 
                                                       averaging=averaging, 
                                                       smoothing=smoothing, width=width)
        
    ## ploting
    ax.plot(x, y, label='Smoothed strain', color='orange', linewidth=2)
    if show_non_smoothed == True:
        ax.plot(filtered_pos, filtered_val, label='Original strain', color='grey', alpha=0.3, linewidth=2)
    if averaging == True:
        cwalls = [0, 1]
    if cwalls[0]%2==0:
        for c in cwalls[::2]:
            xmin = c/2.*(cw_thickness + length_cell) + cw_thickness/2.
            xjunction = xmin + l2*np.cos(lower_angle) #+ cw_thickness/2.
            ax.axvline(x=xmin, linewidth=2, color='darkblue')
            ax.axvline(x=xjunction, linewidth=2, color='red')
        xmax = xmin + length_cell + cw_thickness
        #print(xmin, xmax, xjunction)
        #print((xmax-xmin)/2., xjunction-xmin)
        ax.axvline(x=xmax, linewidth=2, color='darkblue')
    else:
        for c in cwalls[::2]:
            xmax = ((c-1)/2+1)*(cw_thickness + length_cell) + cw_thickness/2.
            xjunction = xmax + l2*np.cos(lower_angle) - (cw_thickness + length_cell)
            ax.axvline(x=xjunction, linewidth=2, color='red')
            ax.axvline(x=xmax, linewidth=2, color='darkblue')
        xjunction = xmax + l2*np.cos(lower_angle) + cw_thickness/2.
        ax.axvline(x=xjunction, linewidth=2, color='red')
        xmin = xmax - (cw_thickness + length_cell)
    
    ## Labels
    title = kwargs.get('title', 'Tension distribution within the cell wall thickness')
    xlabel = kwargs.get('xlabel', 'Horizontal position x (A.U)')
    ylabel = kwargs.get('ylabel', 'Mechanical tension $\sigma_{uu}$ (%)')
    #ylimits = kwargs.get('ylims', (-100.0, 100.0))
    
    ax.set_xlabel(xlabel, fontsize=22)
    ax.set_ylabel(ylabel, fontsize=22)
    ax.set_title(title, fontsize=22)
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    ax.grid(False)
    

def tension_graph_formatting(x, x_junction, parameters, ax, 
                             cell_walls=True, annotations=True, show_leg=False, 
                             **kwargs):
    """Basic formatting of the tension plots. 
    
    Parameters
    ----------
        x : Iterable(float))
            Contains the x position, tension value) of 
            the inner surface of the wall for each segment wall.
        x_junction : float
            The projected x position of the 3W junction.
        parameters : dict
            - keys : str
                Name of the tissue geometrical parameters:
                'l1', 'l2', 'angle_j', 'nb_cell', 'cw_thickness', 
                'width_cell', 'corner_radius', 'cell_size_mesh', 
                'length_cell', 'upper_angle', 'lower_angle'.
            - values : float
                The corresponding values of the parameters.
        ax : matplotlib.figure.axe
            The axis on which the considered graph is displayed.
        cell_walls : boolean
            Displays the cell walls position when true.
        annotations : boolean
            Displays some annotations when true.
        show_leg : boolean
            Displays the graph legend when true.
    
    Other Parameters
    ----------------
        ylims: tuple(float)
            The y limits of the graph.
        title: str
            The title of the graph.
        xlabel: str
            The label of the xaxis.
        ylabel: str
            The label of the yaxis.
        leg_title: str
            The title of the legend.
        leg_pos: str
            The position of the legend.
        color_cw_left: str
            Color of the left wall displayed.
        color_cw_right: str
            Color of the right wall displayed.
        color_3WJ: str
            Color of the 3WJ displayed.
    
    Return
    ------
        None
    """
    
    bottom, top = kwargs.get('ylims', plt.ylim())
    ax.set_ylim([bottom, top])
    
    title = kwargs.get('title','')
    xlabel = kwargs.get('xlabel', 'x (A.U)')
    ylabel = kwargs.get('ylabel', 'Vector field (%)')
    
    ax.set_xlabel(xlabel, fontsize=25)
    ax.set_ylabel(ylabel, fontsize=25)
    ax.set_title(title, fontsize=25)
    
    if show_leg==True:
        leg_title = kwargs.get('leg_title', '')
        leg_pos = kwargs.get('leg_pos', 'lower right')
        leg = ax.legend(fontsize=15, loc=leg_pos)
        leg.set_title(leg_title, prop={'size':15})

    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    ax.grid(True)
    
    if cell_walls == True :
        
        colors = {'cw_left': kwargs.get('color_cw_left', 'slategrey'),
                  'cw_right': kwargs.get('color_cw_right', 'slategrey'),
                  '3WJ': kwargs.get('color_3WJ', 'darkblue')}
    
        ### Cell walls
        ax.axvspan(x[0]-parameters['cw_thickness']/2, x[0]+parameters['cw_thickness']/2, 
                   hatch = '/', color=colors['cw_left'], alpha=0.3, label = 'Cell edges')
        ax.axvline(x=x[0], linewidth=1, color=colors['cw_left'])
        ax.axvline(x=x_junction, linewidth=1, color=colors['3WJ'])
        ax.axvspan(x_junction-parameters['cw_thickness']/2, x_junction+parameters['cw_thickness']/2, 
                   hatch = '/', color=colors['3WJ'], alpha=0.2, label = 'Ajacent 3wj')
        ax.axvline(x=x[-1], linewidth=1, color=colors['cw_right'])
        ax.axvspan(x[-1]-parameters['cw_thickness']/2, x[-1]+parameters['cw_thickness']/2, 
                   hatch = '/', color=colors['cw_right'], alpha=0.3)
   
        
        if annotations == True : 
            ### Annotations
            scale_y=(top-bottom)/7
            left, right = plt.xlim()
            scale_x = (right-left)/8
            # ax.annotate("Adjacent 3WJ", color=colors['3WJ'],
            #             xy=(x_junction+parameters['cw_thickness']/2, bottom+6.502*scale_y), 
            #             xytext=(x_junction+scale_x, bottom+6.5*scale_y), 
            #             fontsize=20, arrowprops=dict(arrowstyle="->", color=colors['3WJ']))
            ax.annotate("", color='black',
                        xy=(x_junction+parameters['cw_thickness']/2, bottom+0.25*scale_y), 
                        xytext=(x[-1]-parameters['cw_thickness']/2, bottom+0.25*scale_y), fontsize=20,
                        arrowprops=dict(arrowstyle="<->", color='black'))
            ax.annotate("L$_{L}$", color='black', 
                        xy=(x_junction+scale_x/2, bottom+0.32*scale_y), 
                        xytext=(x_junction+scale_x/2, bottom+0.32*scale_y), fontsize=18)
            ax.annotate("", color='black',
                        xy=(x[0]+parameters['cw_thickness']/2, bottom+0.5*scale_y), 
                        xytext=(x_junction-parameters['cw_thickness']/2, bottom+0.5*scale_y), fontsize=20,
                        arrowprops=dict(arrowstyle="<->", color='black'))
            ax.annotate("L$_{S}$", color='black', 
                        xy=(x[0]+0.57, bottom+0.57*scale_y), 
                        xytext=(x[0]+scale_x/2, bottom+0.57*scale_y), fontsize=18)

            
def extrema_plot(strn_extrem, parameters, show_maxima=True, **kwargs):
    """ Draw extrema position. 
    
    Parameters
    ----------
        strn_extrem: dict(dict)
            - keys : str
                'min', 'max', 'junction'
            - values : dict
                For the keys 'min' and 'max', the corresponding dict 
                containing a list of positions, intensities and angles. 
                For the key 'junction', the corresponding dict containing 
                for each angle (as key) a junction value (float).
        parameters : dict
            - keys : str
                Name of the tissue geometrical parameters:
                'l1', 'l2', 'angle_j', 'nb_cell', 'cw_thickness', 
                'width_cell', 'corner_radius', 'cell_size_mesh', 
                'length_cell', 'upper_angle', 'lower_angle'.
            - values : float
                The corresponding values of the parameters.
        show_maxima: boolean
            Displays only the minima position when True.
        
    Other Parameters
    ----------------
        title: str
            The title of the graph.
        xlabel: str
            The label of the xaxis.
        ylabel: str
            The label of the yaxis.
        cmap_max: str
            Colormap for the maxima.
        cmap_min: str
            Colormap for the minima.
        
    Return
    ------
        None
    """
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(15, 10))

    title = kwargs.get('title','')
    xlabel = kwargs.get('xlabel', 'Tricellular junction angle (deg)')
    ylabel = kwargs.get('ylabel', 'Tension extrema distance to 3WJ (A.U)')
    
    ax.set_xlabel(xlabel, fontsize=25)
    ax.set_ylabel(ylabel, fontsize=25)
    ax.set_title(title, fontsize=25)
    
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    ax.grid(True, linewidth=0.5)
    
    cmap_min = kwargs.get('cmap_min', 'Blues_r')
    minplot = ax.scatter(strn_extrem['min']['angles'], strn_extrem['min']['position'], 
                         c=strn_extrem['min']['intensity'], 
                         cmap=cmap_min, marker='o', s=150, edgecolors='lightblue')
    cbarmin = plt.colorbar(minplot, ax=ax, pad=0.025, fraction=0.04)
    cbarmin.set_label('Tension minima amplitude', fontsize=14)
    
    if show_maxima==True:
        cmap_max = kwargs.get('cmap_max', 'Reds')
        maxplot = ax.scatter(strn_extrem['max']['angles'], strn_extrem['max']['position'], 
                             c=2*(np.array(strn_extrem['max']['intensity'])), 
                             cmap=cmap_max, marker='o', s=150, edgecolors='lightcoral')
        cbarmax = plt.colorbar(maxplot, ax=ax, pad=0.075, fraction=0.04)
        cbarmax.set_label('Tension maxima amplitude', fontsize=14)
    

    ax.axhline(y=0, linewidth=1, color='darkblue', alpha=0.5)
    ax.axhspan(0-parameters['cw_thickness']/2, 0+parameters['cw_thickness']/2, 
               hatch = '/', color='darkblue', alpha=0.15)