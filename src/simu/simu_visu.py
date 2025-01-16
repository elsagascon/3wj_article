"""
Module for simulation results visualization.
-------------------------------------------------

This module encompass all needed function for results visualization. 
The vector fields shoud be first processed using methods defined in
simu_analysis.
7 methods are defined :
    - plot_tension()
    - tension_graph_formatting()
    - display_lateral_walls_strain()
    - extrema_plot()
    - display_strain_components()
    - display_strain_components_compiled()
    - format_compiled_strain()

"""
## IMPORTS
import os

import numpy as np
import matplotlib.pyplot as plt

from simu_analysis import vtx_sort_smooth

## A- Methods for visualization of simulations on artificial & segmented meshes.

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
    
def graph_formatting(x, x_junction, parameters, ax, 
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
                        xy=(x[0]+parameters['cw_thickness']/2, bottom+0.25*scale_y), 
                        xytext=(x_junction-parameters['cw_thickness']/2, bottom+0.25*scale_y), fontsize=20,
                        arrowprops=dict(arrowstyle="<->", color='black'))
            ax.annotate("L$_{S}$", color='black', 
                        xy=(x[0]+0.57, bottom+0.32*scale_y), 
                        xytext=(x[0]+scale_x/2, bottom+0.32*scale_y), fontsize=18)

def display_lateral_walls_strain(vtx, junction_coord, component, cplate=0., 
                                 smoothing_width=32, cw=0.08, original=True,
                                 saving_strain=True, path='', **kwargs):
    """Draw the field distribution within the lateral wall. 
    The cell geometry is apparent.
    
    Parameters
    ----------
        vtx : dict(float)
            The vector field to plot. Dictionnary keys are the field components 
            (Tangent, orthogonal and shear).
        junction_coord : numpy array
            The coordinates of the caracteristic points representing the lateral 
            walls of the considered mesh.
        component : string
            The field component to consider : 'tangent', 'orthogonal' or 'shear'.
        cplate : Iterable(float)
            Positions of the cell plate extracted from the confocal images.
        smoothing_width : float
            The width (stand. dev.) of the Gaussian kernel used to 
            filter the signal using vtx_sort_smooth().
        cw : float
            The cell wall thickness. Should be normalized if the signal is.
        original : bool
            Whether to display the sorted signal prior to gaussian smoothing.
            Default is True.
        saving_strain : boolean 
            Save the figure depicting the field distribution when True.
        path : string
            Saving path.

    Return
    ------
        None
    
    Notes:
    ------
        - vtx : Could be strain, stress or energy. Should be projected over the 
        wall axis using the tension_projection method. 
    """
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(15, 10))

    ## Labels
    xlabel = '$\mathcal{x}$ (A.U)'
    colors = {'cw_left': 'slategrey',
             'cw_right': 'slategrey',
             '3WJ': 'darkblue',
             'cplate': 'black',
             'tangent': 'darkred',
             'orthogonal': 'orange',
             'shear': 'navy',
             'energy':'olive',
             'stress':'mediumvioletred'}
    
    labels = {'tangent': 'Tangent strain $\epsilon_{xx}$',
              'orthogonal': 'Orthogonal strain $\epsilon_{yy}$',
              'shear': 'Shear strain $\epsilon_{xy}$',
              'energy': '$\\tilde{\mathcal{E}}_e$ (%)',
              'stress': 'Tangent stress $\sigma_{xx}$'}
        
    x2 =  junction_coord[0][0][0] - cw
    cwalls = [0, -1]
    for i in np.arange(len(junction_coord)):
        if isinstance(junction_coord[i][-1][0], float):
            n = len(junction_coord[i])-2
            x2 = junction_coord[i][-1][0]
        else:
            n = len(junction_coord[i])-3
            x2 = junction_coord[i][-2][0]
        cwalls = [cwalls[1]+1, cwalls[1]+1+n]
        
        sorted_pos, sorted_val, x, y = vtx_sort_smooth(param=[], filtered_field=vtx[component],
                                                    cwalls=cwalls, averaging = False, 
                                                    smoothing=True, width=smoothing_width, x_length=1024)
        
        if original:
            ax.plot(sorted_pos, sorted_val, label='Original strain', color=colors[component], linewidth=0.3)
        ax.plot(x, y, color=colors[component], linewidth=2)
            
        # Plot formatting
        if isinstance(junction_coord[i][-1][0], float):
            for j in range(1, n+1):
                ax.axvline(x=junction_coord[i][j][0], linewidth=1, color=colors['3WJ']) # junction pos
                ax.axvspan(junction_coord[i][j][0]-cw/2, junction_coord[i][j][0]+cw/2, 
                            hatch = '/', color=colors['3WJ'], alpha=0.2)
        ax.axvline(x=junction_coord[i][1][0], linewidth=1, color=colors['3WJ']) # junction pos
        ax.axvline(x=junction_coord[i][0][0], linewidth=1, color=colors['cw_left']) # first wall pos
        ax.axvline(x=x2, linewidth=1, color=colors['cw_right']) # 2nd wall pos
        ax.axvspan(junction_coord[i][1][0]-cw/2, junction_coord[i][1][0]+cw/2, 
                    hatch = '/', color=colors['3WJ'], alpha=0.2) 
        ax.axvspan(junction_coord[i][0][0]-cw/2, junction_coord[i][0][0], 
                    hatch = '/', color=colors['cw_left'], alpha=0.2) 
        ax.axvspan(x2, x2+cw/2, hatch = '/', color=colors['cw_right'], alpha=0.2) 

        if cplate != 0.:
            ax.axvspan(-cplate[-1] - cw/2., -cplate[-1] + cw/2., 
                       hatch = '/', color=colors['cplate'], alpha=0.1, 
                       label='Cell plate attachment') 
            if len(cplate) == 2:
                ax.axvspan(-cplate[0] - cw/2., -cplate[0] + cw/2., 
                        hatch = '/', color=colors['cplate'], alpha=0.1) 
            
        ax.set_xlabel(xlabel, fontsize=22)
        ax.set_ylabel(labels[component], fontsize=22)
        ax.tick_params(axis='x', labelsize=18)
        ax.tick_params(axis='y', labelsize=18)
        ax.set_ylim(kwargs.get('ylims',plt.ylim()))
        ax.grid(True)

        ## fig saving
        if saving_strain : 
            result_path = path + component +"_lateral_cw.svg"
            plt.savefig(result_path, transparent=True)
            
def extrema_plot(strn_extrem, **kwargs):
    """ Draw extrema position. 
    
    Parameters
    ----------
        strn_extrem: dict(dict)
            - keys : float
                tested values for a given geometrical parameter
            - values : array
                The positions and values of the vector field extrema.
     
    Other Parameters
    ----------------
        title: str
            The title of the graph.
        xlabel: str
            The label of the xaxis.
        ylabel: str
            The label of the yaxis.
        cmap: str
            Colormap for the extrema.
        cw: array
            Wall thicknesses.
        ylim: float
            Min value for y axis. 
        cbar_lab: str
            Label of the colorbar.
    Return
    ------
        None
    """
    figsize = kwargs.get('figsize', (15, 10))
    _, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)

    # Colormap of extrema magnitude
    cmap = kwargs.get('cmap', 'Blues_r')
    xtrm_pos = np.array(list(strn_extrem.values()))
    xtrmplot = ax.scatter(np.array(list(strn_extrem.keys())), xtrm_pos[:,0], 
                            c=xtrm_pos[:,1], 
                            cmap=cmap, marker='o', s=300, edgecolors='lightblue')
    
    # Colorbar formatting
    cbar_lab = kwargs.get('cbar_lab','Relative energy minima (%)')
    cbar = plt.colorbar(xtrmplot, ax=ax, pad=0.025, fraction=0.04)
    cbar.set_label(cbar_lab, fontsize=22)
    cbar.ax.tick_params(labelsize=18)

    # Display tricellular junction position
    cw = kwargs.get('cw_thickness', np.zeros(len(strn_extrem.keys())))
    ax.axhline(y=0, linewidth=3, color='darkblue', alpha=0.5)
    ax.vlines(x=np.array(list(strn_extrem.keys())), ymin=-cw/2., ymax=cw/2.,
              color='darkblue', alpha=0.1, linewidth=100)
    
    # Graph formatting : add labels, title, set axis tick size and limits.
    title = kwargs.get('title','')
    xlabel = kwargs.get('xlabel', 'Parameter space exploration')
    ylabel = kwargs.get('ylabel', '$\Delta$ (%)')
    ylim = kwargs.get('ylim',None)
    
    ax.set_title(title, fontsize=25)
    ax.set_xlabel(xlabel, fontsize=25)
    ax.set_ylabel(ylabel, fontsize=25)
    
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    ax.set_ylim(bottom=ylim)
    ax.grid(True, linewidth=0.5)
    
    # Annotations
    annotate = kwargs.get('annotate',False)
    mean_cell = kwargs.get('mean_value',None)
    if annotate:
        dy = .05*xtrm_pos[0,0]
        for x, y in zip(np.array(list(strn_extrem.keys())), xtrm_pos):
            ax.annotate(f'{y[1]:.1f}',
                        (x,y[0]+dy),
                        ha='center',
                        fontsize=16) 
        if mean_cell != None:
            ax.annotate('* Mean cell',
                        (mean_cell,dy),
                        fontsize=17) 

## B- Methods for visualization specific to simulations on segmented meshes.

def display_field_components(vtx, junction_coord, cplate, energy=False,
                              display_tangential=True,display_orthogonal=True,
                              display_shear=True,saving=True, path=''):
    """ Draw the field distribution within the considered cell wall. 
    The cell geometry is apparent.
    
    Parameters
    ----------
        vtx : dict(float)
            The vector field to plot. Dictionnary keys are the field components 
            (Tangent, orthogonal and shear).
        junction_coord : numpy array
            The coordinates of the caracteristic points representing the lateral 
            walls of the considered mesh.
        xinit : float
            First x coordinate to consider on the cell wall.
        cplate : Iterable(float)
            Positions of the cell plate extracted from the confocal images.
        energy: boolean
            When True, consider the Energy (product of the strain and the stress).
            Default value is false.
        display_tangential : boolean
            Display the tangent component on the plot when True.
        display_orthogonal : boolean
            Display the orthogonal component on the plot when True.
        display_shear : boolean
            Display the shear component on the plot when True.
        saving : boolean 
            Save the resulting figure when True.
        path : string
            Saving path.

    Return
    ------
        None
    
    Notes:
    ------
        - vtx : Could be strain, stress or energy. Should be projected over the 
        wall axis using the tension_projection method. 
    """
    nrows = len(junction_coord)
    fig, ax = plt.subplots(nrows=nrows, ncols=1, figsize=(15, 10*nrows))

    ## Labels
    title = 'Tension distribution within the central cell wall'
    xlabel = 'Horizontal position x (A.U)'
    if energy :
        ylabel = 'Potential energy $\sigma$.$\epsilon$'
        label_name = 'energy'
    else:    
        ylabel = 'Strain $\epsilon$ (%)'
        label_name = 'strain'
      
    colors = {'cw_left': 'slategrey',
              'cw_right': 'slategrey',
              '3WJ': 'darkblue',
              'cplate': 'black'}
        
    x2 =  junction_coord[0][0][0] - 0.08 
    cwalls = [0, -1]
    for i in np.arange(nrows):
        cw = junction_coord[i][0][0] - x2
        # print(f'junction_coord[i][0][0] : {junction_coord[i][0][0]}, cw : {cw} , x2 : {x2}')
        if isinstance(junction_coord[i][-1][0], float):
            n = len(junction_coord[i])-2
            x2 = junction_coord[i][-1][0]
        else:
            n = len(junction_coord[i])-3
            x2 = junction_coord[i][-2][0]
        cwalls = [cwalls[1]+1, cwalls[1]+1+n]
        # print(f'junction_coord[i][-1][0] : {junction_coord[i][-1][0]}, n : {n}, cwalls : {cwalls}')

        components = label_name
        if display_tangential:
            components += '_tangent'
            _, _, x, y_uu = vtx_sort_smooth(param=[], filtered_field=vtx['tangent'],
                                            cwalls=cwalls, averaging = False, 
                                            smoothing=True, width=35, x_length=1024)
            x = (x-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])
            ax[i].plot(x, y_uu, label=f'Tangential {label_name}', color='darkred', linewidth=2)
        if display_orthogonal:
            components += '_orthogonal'
            _, _, x, y_vv = vtx_sort_smooth(param=[], filtered_field=vtx['orthogonal'],
                                            cwalls=cwalls, averaging = False, 
                                            smoothing=True, width=30, x_length=1024)
            x = (x-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])
            ax[i].plot(x, y_vv, label=f'Orthogonal {label_name}', color='orange', linewidth=2)
        if display_shear:
            components += '_shear'
            _, _, x, y_uv = vtx_sort_smooth(param=[], filtered_field=vtx['shear'],
                                            cwalls=cwalls, averaging = False, 
                                            smoothing=True, width=30, x_length=1024)
            x = (x-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])
            ax[i].plot(x, y_uv, label=f'Shear {label_name}', color='navy', linewidth=2)
        #ax[i].plot(sorted_pos, sorted_val, label='Original strain', color='brown', linewidth=0.5)
            
        # Plot formatting
        if isinstance(junction_coord[i][-1][0], float):
            for j in range(1, n+1):
                ax[i].axvline(x=(junction_coord[i][j][0]-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                            linewidth=1, color=colors['3WJ']) # junction pos
                ax[i].axvspan((junction_coord[i][j][0]-cw/2-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                            (junction_coord[i][j][0]+cw/2-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                            hatch = '/', color=colors['3WJ'], alpha=0.2, label = 'Adjacent 3wj')  
        ax[i].axvline(x=0, linewidth=1, color=colors['cw_left']) # first wall pos
        ax[i].axvline(x=1, linewidth=1, color=colors['cw_right']) # 2nd wall pos
        ax[i].axvspan((-cw/2.)/(x2-junction_coord[i][0][0]), (cw/2.)/(x2-junction_coord[i][0][0]), 
                    hatch = '/', color=colors['cw_left'], alpha=0.2, label = 'Cell edges') 
        ax[i].axvspan((x2-cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                    (x2+cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                    hatch = '/', color=colors['cw_right'], alpha=0.2)
        
        if i == 1:
            ax[i].axvspan((-cplate[-1] - cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                        (-cplate[-1] + cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                        hatch = '/', color=colors['cplate'], alpha=0.25, label='Cell plate attachment') 
        if i == 2 & len(cplate)==2:
            ax[i].axvspan((-cplate[0] - cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                        (-cplate[0] + cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]), 
                        hatch = '/', color=colors['cplate'], alpha=0.25, label='Cell plate attachment') 
        ax[i].set_xlabel(xlabel, fontsize=22)
        ax[i].set_ylabel(ylabel, fontsize=22)
        ax[i].set_title(title, fontsize=22)
        ax[i].tick_params(axis='x', labelsize=18)
        ax[i].tick_params(axis='y', labelsize=18)
        ax[i].grid(True)
        ax[i].legend(fontsize=17)

    ## fig saving
    if saving : 
        result_path = path + '_' + components + ".pdf"
        plt.savefig(result_path, transparent=True)

def display_field_components_compiled(vtx, junction_coord, xinit, ax, component,
                                       origin='3WJ', alpha=1.):
    """ Draw the field distribution within the considered cell wall for meshes extracted 
    from segmented data. The cell geometry is apparent.
    
    Parameters
    ----------
        vtx : dict(float)
            The vector field to plot. Dictionnary keys are the field components 
            (Tangent, orthogonal and shear).
        junction_coord : numpy array
            The coordinates of the caracteristic points representing the lateral 
            walls of the considered mesh.
        xinit : float
            First x coordinate to consider on the cell wall.
        ax : matplotlib.axes.Axes
            Axis on wotch the the field will be displayed.
        component : string
            The field component to consider: 'tangent', 'orthogonal', 'shear', 
            'enrgy' or 'stress'.
        origin : string
            The wall associated to the origin of the graph. The data will be aligned 
            at this given position. Could be '3wj', 'edge' or 'double'.
        saving : boolean 
            Save the resulting figure when True.
        path : string
            Saving path.

    Return
    ------
        None
    """
    if isinstance(junction_coord[0][0],float):
        junction_coord = [junction_coord]

    nrows = len(junction_coord)
    
    ## Labels
    label_name = ''
    if component!='energy' :
        label_name = 'strain'
      
    colors = {'cw_left': 'slategrey', #'darkseagreen'
              'cw_right': 'slategrey',
              '3WJ': 'darkblue',
              'cplate': 'black',
              'tangent':'darkred',
              'orthogonal':'orange',
              'shear':'navy',
              'energy':'olive',
              'stress':'mediumvioletred'}
        
    x2 =  xinit 
    cwalls = [0, -1]
    for i in np.arange(nrows):
        cw = junction_coord[i][0][0] - x2
        if isinstance(junction_coord[i][-1][0], float):
            n = len(junction_coord[i])-2
            x2 = junction_coord[i][-1][0]
        else:
            n = len(junction_coord[i])-3
            x2 = junction_coord[i][-2][0]
        cwalls = [cwalls[1]+1, cwalls[1]+1+n]
        
        _, _, x, y = vtx_sort_smooth(param=[], filtered_field=vtx[component],
                                        cwalls=cwalls, averaging = False, 
                                        smoothing=True, width=35, x_length=1024)
        
        if origin=='double':
            xj1 = (junction_coord[i][1][0]-junction_coord[i][1][0])/(junction_coord[i][2][0]-junction_coord[i][1][0])
            junction2 = (junction_coord[i][2][0]-junction_coord[i][1][0])/(junction_coord[i][2][0]-junction_coord[i][1][0])
            x = (x-junction_coord[i][1][0])/(junction_coord[i][2][0]-junction_coord[i][1][0])
            ax.plot(x, y, label=f'{component} {label_name}', color=colors[component], linewidth=2,alpha=alpha)
            
            # Plot formatting
            ax.axvline(x=x[0], linewidth=1, color=colors['cw_left']) # first wall pos
            ax.axvline(x=x[-1], linewidth=1, color=colors['cw_right']) # 2nd wall pos
            ax.axvspan(x[0]-(cw/2.)/(junction_coord[i][2][0]-junction_coord[i][1][0]), 
                       x[0]+(cw/2.)/(junction_coord[i][2][0]-junction_coord[i][1][0]), 
                        hatch = '/', color=colors['cw_left'], alpha=0.3*alpha, label = 'Cell edges') 
            ax.axvspan(x[-1]-(cw/2.)/(junction_coord[i][2][0]-junction_coord[i][1][0]), 
                       x[-1]+(cw/2.)/(junction_coord[i][2][0]-junction_coord[i][1][0]), 
                        hatch = '/', color=colors['cw_right'], alpha=0.3*alpha)
        else:
            xj1 = 0
            if origin=='3WJ' or origin=='3wj':
                xj1 = (junction_coord[i][1][0]-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])
                if xj1<0.5:
                    x = (x-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]) #- xj1 
                    x = np.flip(x) - (1-xj1)
                    
                    # Plot formatting
                    ax.axvline(x=xj1, linewidth=1, color=colors['cw_left']) # first wall pos
                    ax.axvline(x=-1+ xj1, linewidth=1, color=colors['cw_right']) # 2nd wall pos
                    ax.axvspan(-(-cw/2.)/(x2-junction_coord[i][0][0])+ xj1, 
                               -(cw/2.)/(x2-junction_coord[i][0][0])+ xj1, hatch = '/', 
                                color=colors['cw_left'], alpha=0.3*alpha, label = 'Cell edges') 
                    ax.axvspan(-(x2-cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])+ xj1, 
                               -(x2+cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])+ xj1, 
                                hatch = '/', color=colors['cw_right'], alpha=0.3*alpha)
                else:
                    x = (x-junction_coord[i][0][0])/(x2-junction_coord[i][0][0]) - xj1
                    # Plot formatting
                    ax.axvline(x=0- xj1, linewidth=1, color=colors['cw_left']) # first wall pos
                    ax.axvline(x=1- xj1, linewidth=1, color=colors['cw_right']) # 2nd wall pos
                    ax.axvspan((-cw/2.)/(x2-junction_coord[i][0][0])- xj1, 
                                (cw/2.)/(x2-junction_coord[i][0][0])- xj1, hatch = '/', 
                                color=colors['cw_left'], alpha=0.3*alpha, label = 'Cell edges') 
                    ax.axvspan((x2-cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])- xj1, 
                                (x2+cw/2.-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])- xj1,
                                hatch = '/', color=colors['cw_right'], alpha=0.3*alpha)
                                     
            else:
                junction = (junction_coord[i][1][0]-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])
                ax.axvline(x=junction, linewidth=1, color=colors['3WJ']) # first wall pos
                ax.axvspan(junction-(cw/2.)/(x2-junction_coord[i][0][0]), 
                        junction+(cw/2.)/(x2-junction_coord[i][0][0]), 
                        hatch = '/', color=colors['3WJ'], alpha=0.3*alpha)
            
                x = (x-junction_coord[i][0][0])/(x2-junction_coord[i][0][0])- xj1
            ax.plot(x, y, label=f'{component} {label_name}', color=colors[component], 
                    linewidth=2,alpha=alpha)

def compiled_field_plot_formatting(ax, component, origin='3WJ', cw=0.05, annotate=False,**kwargs):
    """ Format the figure obtanied using display_strain_components_compiled().
    
    Parameters
    ----------
        ax : matplotlib.axes.Axes
            Axis on wotch the the field will be displayed.
        component : string
            The field component to consider: 'tangent', 'orthogonal', 'shear', 
            'enrgy' or 'stress'.
        origin : string
            The wall associated to the origin of the graph. The data will be aligned 
            at this given position. Could be '3wj', 'edge' or 'double'.
        cw : float
            Thickness of the cell wall of the considered mesh.
        annotate : bool
            Add arrows indicating the cell walls position when True.


    Other parameters
    ----------------
        title: string
        xlabel: string
        ylabel: string

    Return
    ------
        None
    """
    ## Labels
    title = kwargs.get('title','Compilation of meshes extracted from segmented root cells adjacent to a 3WJ')
    if origin =='double':
        title = title[:-5]+'two 3WJ'
    xlabel = kwargs.get('xlabel', 'Horizontal position x (A.U)')
    if component == 'energy' :
        label = 'Potential energy $\sigma$.$\epsilon$'
    else:    
        label = component.capitalize() + ' strain $\epsilon$ (%)'
    ylabel=kwargs.get('ylabel',label)  
    color = 'slategrey'
    if origin=='3wj' or origin=='3WJ' or origin=='double':
        color = 'darkblue'
    
    # Plot formatting
    ax.axvline(x=0, linewidth=1, color=color) # junction pos
    ax.axvspan(cw/2,-cw/2,hatch = '/', color=color, alpha=0.2)

    if origin !='3WJ' and origin != '3wj':
        ax.axvline(x=1, linewidth=1, color=color) # junction pos
        ax.axvspan(1+cw/2,1-cw/2,hatch = '/', color=color, alpha=0.2)
    
    if annotate:
        bottom, top = ax.get_ylim()
        left, right = ax.get_xlim()
        
        scale_y = (top - bottom) / 7
        scale_x = (right - left) / 8

        ax.annotate("", 
                    color='black',
                    xy=(cw/2, bottom + 6.5 * scale_y), 
                    xytext=(scale_x*2.5-cw/2, bottom + 6.5 * scale_y), 
                    fontsize=20,
                    arrowprops=dict(arrowstyle="<->", 
                                    color='black'))
        
        ax.annotate("L$_{S}$", 
                    color='black', 
                    xy=(scale_x/2.2, bottom + 6.6 * scale_y), 
                    xytext=(scale_x/2, bottom + 6.6 * scale_y), 
                    fontsize=18)
        
        ax.annotate("", 
                    color='black',
                    xy=(-scale_x*3.3 + cw/2, bottom + 6.5 * scale_y), 
                    xytext=(-cw/2, bottom + 6.5 * scale_y), 
                    fontsize=20,
                    arrowprops=dict(arrowstyle="<->", 
                                    color='black'))
        
        ax.annotate("L$_{L}$", 
                    color='black', 
                    xy=(-0.6 + scale_x, bottom + 6.6 * scale_y), 
                    xytext=(-0.6 + scale_x, bottom + 6.6 * scale_y),
                    fontsize=18)

    ax.set_xlabel(xlabel, fontsize=22)
    ax.set_ylabel(ylabel, fontsize=22)
    ax.set_title(title, fontsize=20)
    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18)
    ax.grid(axis='y')