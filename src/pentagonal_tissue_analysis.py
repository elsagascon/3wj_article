import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from math import sqrt, pi

from bvpy.domains import Rectangle
from bvpy.domains import Disk
from bvpy.utils.post_processing import SolutionExplorer

def default_tissue_parameters(parameter,double_3wj=False):
    """Calculates the geometrical tissue parameters.
    
    Parameters
    ----------
        parameter : dict
            - key : str
                Name of the parameters that are not set with the default value.
            - values : float
                Corresponding parameter values.
    
    Return
    ------
        results : dict
            - keys : str
                Name of the geoetrical parameters:
                'l1', 'l2', 'angle_j', 'nb_cell', 'cw_thickness', 'width_cell', 
                'corner_radius', 'cell_size_mesh', 'length_cell', 
                'upper_angle', 'lower_angle'.
            - values : float
                The corresponding values of the parameters.


    """
    results = {}
    
    l1=parameter.get('l1', 1.25) # 1.25
    l2=parameter.get('l2', 0.75)
    if double_3wj:
        l3=parameter.get('l3', 1.2)
    else:
        l3=0.
    angle_j=parameter.get('angle_j', pi*132/180) 
    nb_cell=parameter.get('nb_cell', 4)
    cw_thickness=parameter.get('cw_thickness', 0.05) 
    width_cell=parameter.get('width_cell', 4) # 2.75
    corner_radius=parameter.get('corner_radius', 0.05)
    cell_size_mesh=parameter.get('cell_size_mesh', 0.015)
    
    l1r = l1 - 2*corner_radius
    l2r = l2 - 2*corner_radius
    
    length_cell_r=sqrt(l1r**2+l2r**2-(2*l1r*l2r*np.cos(angle_j)))
    length_cell = length_cell_r + 2*corner_radius
    
    upper_angle = np.arccos((l1r**2 - l2r**2 + length_cell_r**2)
                            / (2*l1r*length_cell_r))
    lower_angle = np.arccos((l2r**2 + length_cell_r**2 - l1r**2)
                            / (2*length_cell_r*l2r))
    results = {'l1':l1,
               'l2':l2, 
               'l3':l3,
               'angle_j':angle_j, 
               'nb_cell':nb_cell,
               'cw_thickness':cw_thickness,
               'width_cell':width_cell,
               'corner_radius':corner_radius,
               'cell_size_mesh':cell_size_mesh,
               'length_cell':length_cell,
               'upper_angle':upper_angle,
               'lower_angle':lower_angle,
               'length_ratio':min(l1,l2)/(l1+l2)}
    
    return results

def junction_coordinates(parameters):
    length_cell = parameters['length_cell']
    l2 = parameters['l2']
    cw_thickness = parameters['cw_thickness']
    width_cell = parameters['width_cell']
    nb_cell = parameters['nb_cell']
    lower_angle = parameters['lower_angle']
    
    # x0i = [i*(length_cell+cw_thickness) + cw_thickness  for i in range(nb_cell)]
    x0i = list(map(lambda x:x*(length_cell+cw_thickness) + cw_thickness, range(nb_cell)))
    x2i = x0i[1:]
    y0i = [width_cell+cw_thickness for _ in x2i]
    
    x1i = x0i[:-1] + l2*np.cos(lower_angle)
    y1i = y0i + l2*np.sin(lower_angle)

    lateral_walls = [list(zip(x0i[:-1], y0i)), list(zip(x1i, y1i)), list(zip(x2i, y0i))]
    return list(zip(*lateral_walls))

def tension_filtering(param, fenics_vtx, epsilon=0,pressure=1):
    """ Geometrical filtering of the tension. 
    
    Parameters
    ----------
        param : dict
            - keys : str
                Name of the tissue geometrical parameters:
                'l1', 'l2', 'angle_j', 'nb_cell', 'cw_thickness', 'width_cell', 
                'corner_radius', 'cell_size_mesh', 'length_cell', 
                'upper_angle', 'lower_angle'.
            - values : float
                The corresponding values of the parameters.
        fenics_vtx : fenics.function
            The vector field to filter (either strain or stress).
        epsilon : float
            Offset in y applied to the filtration line. 
            Must be between 0 and the cell wall thickness.
        pressure : int
            Loading pressure of the tissue. If provided the Potencial Energy will
            be normalised by it.
    
    Return
    ------
        vtx_all : Iterable(float))
            Contains the vertices (x position, tension value) of the inner surface 
            of the wall for each segment wall. Keys are 'tangent', 'orthogonal', 
            'shear' and 'energy'.

    """
    length_cell = param['length_cell']
    l2 = param['l2']
    cw_thickness = param['cw_thickness']
    width_cell = param['width_cell']
    cell_size = param['cell_size_mesh']
    nb_cell = param['nb_cell']
    upper_angle = param['upper_angle']
    lower_angle = param['lower_angle']
    
    xi = [i*(length_cell+cw_thickness) + cw_thickness  for i in range(nb_cell)] #/2.
    yi = [width_cell+cw_thickness for _ in xi] #-np.tan(lower_angle)*cw_thickness/2.
    precision = 2*cell_size  #cell_size/2.
    #epsilon = cw_thickness*0.1/np.cos(lower_angle)

    vtx_all = {'tangent':[], 'orthogonal':[], 'shear':[], 'energy':[], 'stress':[]}
    
    for i, (x0, y0) in enumerate(zip(xi, yi)):
        ## x0, y0 are the inital coordinate for a given cell of the tissue
        if(i>0):
            vtx_uu, vtx_uv, vtx_vv, wrk, strss = [], [], [], [], []
            ## selectioning the inner surface points of l1 (according to precision)
            x2 = x0 - cw_thickness #/2.
            print(f'x2: {x2}')
            position, mid_strain = fenics_vtx['strain'].geometric_filter(axe='x', threshold=[x1, x2+cw_thickness/2.], 
                                                           comparator=['>=', '<='], 
                                                           return_position=True)
            _, mid_stress = fenics_vtx['stress'].geometric_filter(axe='x', 
                                                    threshold=[x1, x2+cw_thickness/2.], 
                                                    comparator=['>=', '<'], 
                                                    return_position=True)
            for pos, strn, strs in zip(position, mid_strain, mid_stress):
                y_th = y0 + (x2-pos[0])*np.tan(upper_angle) + epsilon
                if abs(pos[1]-y_th)<=precision:
                    u = np.array([np.cos(upper_angle), -np.sin(upper_angle)])
                    v = np.array([np.sin(upper_angle), np.cos(upper_angle)])
                    str_uu = np.dot(np.dot(u, strn), u)
                    str_uv = np.dot(np.dot(u, strn), v)
                    str_vv = np.dot(np.dot(v, strn), v)
                    work = np.einsum('ij,ij->',strs, strn)
                    wrk.append((pos[0], work/pressure))
                    vtx_uu.append((pos[0], str_uu))
                    vtx_uv.append((pos[0], str_uv))
                    vtx_vv.append((pos[0], str_vv))
                    strss.append((pos[0], np.dot(np.dot(u, strs), u)))
            
            vtx_all['tangent'].append(vtx_uu)
            vtx_all['orthogonal'].append(vtx_vv)
            vtx_all['shear'].append(vtx_uv)
            vtx_all['energy'].append(wrk)
            vtx_all['stress'].append(strss)

        if(i<len(xi)-1):
            vtx_uu, vtx_uv, vtx_vv, wrk, strss = [], [], [], [], []
            ## selectioning the inner surface points of l2 (according to precision)
            x1 = x0 + l2*np.cos(lower_angle)
            print(f'x0: {x0}, x1: {x1}')
            position, mid_strain = fenics_vtx['strain'].geometric_filter(axe='x', 
                                                                         threshold=[x0-cw_thickness/2., x1], 
                                                                         comparator=['>=', '<'], 
                                                                         return_position=True)
            _, mid_stress = fenics_vtx['stress'].geometric_filter(axe='x', 
                                                                  threshold=[x0-cw_thickness/2., x1], 
                                                                  comparator=['>=', '<'], 
                                                                  return_position=True)
            for pos, strn, strs in zip(position, mid_strain, mid_stress):
                y_th = y0 + (pos[0]-x0)*np.tan(lower_angle) + epsilon
                if abs(pos[1]-y_th)<=precision:
                    u = np.array([np.cos(lower_angle), np.sin(lower_angle)])
                    v = np.array([-np.sin(lower_angle), np.cos(lower_angle)])
                    str_uu = np.dot(np.dot(u, strn), u)
                    str_uv = np.dot(np.dot(u, strn), v)
                    str_vv = np.dot(np.dot(v, strn), v)
                    work = np.einsum('ij,ij->',strs, strn)
                    wrk.append((pos[0], work/pressure))        
                    vtx_uu.append((pos[0], str_uu))
                    vtx_uv.append((pos[0], str_uv))
                    vtx_vv.append((pos[0], str_vv))
                    strss.append((pos[0], np.dot(np.dot(u, strs), u)))
            
            vtx_all['tangent'].append(vtx_uu)
            vtx_all['orthogonal'].append(vtx_vv)
            vtx_all['shear'].append(vtx_uv)
            vtx_all['energy'].append(wrk)
            vtx_all['stress'].append(strss)

    return vtx_all

def vtx_sort_smooth(param, filtered_field,
                    cwalls=[2, 3], averaging = True, 
                    smoothing=True, normalised_cw=False,
                    width=20, x_length=1024):
    """Sorts and smoothes a noisy signal. 
    
    Parameters
    ----------
        field: fenics.Function
            The vector field to smoothen (either strain or stress).
        cwalls : Iterable(int)
            List of considered segments of the tissue (between 0 and nb_cell). 
            Default value is [2, 3], the central walls for a 4 cell tissue. 
        averaging : boolean
            the data if it is equal to 'True'.
        smoothing : boolean
            Smoothes the data if it is equal to 'True'.
        normalised_cw : boolean
            Normalised the cell length if it is equal to 'True'.
        x_length : int
            Number of x coordinates on which the signal will be 
            interpolated. Default value is 1024.
        width: float
            The width (stand. dev.) of the Gaussian kernel used to 
            filter the signal. Default value is 20.
        

    Returns
    -------
        sorted_pos : list(float)
            The vertex positions sorted according to the x coordinate.
        sorted_val : list(float)
            The vertex values sorted according to the x coordinate.
        x : list(float)
            The x-span along which the smoothed signal is defined.
        y : numpy.ndarray(float)
            The filtered values.
    """
    dtype = [('position', float), ('tension', float)]
    
    sorted_pos = []
    sorted_val = []
    all_strain = []

    ## Vtx sorting according to their respective position
    l = 0
    for i, cw in enumerate(cwalls):
        if averaging == True :
            l0 = param['length_cell'] +  param['cw_thickness'] #+ param['cell_size_mesh']
    
            if cw%2==0:
                #print('cw is pair')
                l= l0*cw/2.
                for elmt in filtered_field[cw]:
                    elmt = (elmt[0] - l, elmt[1])
                    all_strain.append(elmt)
            elif cw%2==1:
                #print('cw is not pair')
                for elmt in filtered_field[cw]:
                    elmt = (elmt[0] - l, elmt[1])
                    all_strain.append(elmt)
        else:
            all_strain.extend(filtered_field[cw])
    
    strn_vs_pos = np.array(all_strain, dtype=dtype)
    sorted_strn_vs_pos = np.sort(strn_vs_pos, order='position')
    for vtx in sorted_strn_vs_pos : 
        sorted_pos.append(vtx[0])
        sorted_val.append(vtx[1])        

    ## Gaussian filtering
    if smoothing :
        ## Linear interpolation
        x = np.linspace(sorted_pos[0], sorted_pos[-1], x_length)
        y_interp = np.interp(x, sorted_pos, sorted_val)
        y = gaussian_filter1d(y_interp, width)
    else: 
        x, y = 0, 0

    # if normalised_cw:
    #     x = (x-x[0])/(x[-1]-x[0])
    return sorted_pos, sorted_val, x, y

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
    
    ## Annotation
    #ax.annotate("Cell length (L)", color='darkblue', xy=(xmin+.015, -0.01), 
    #            xytext=(xmin + .015, -0.01), fontsize=20)
    #ax.annotate("", color='black', xy=(xmin, -.015), 
    #            xytext=(xmax, -.015), fontsize=20,
    #            arrowprops=dict(arrowstyle="<->", color='darkblue'))
    #ax.annotate("Adjacent 3WJ", color='red',
    #            xy=(xjunction, 0.), xytext=(xjunction+.15, 0.), fontsize=20,
    #            arrowprops=dict(arrowstyle="->", color='red'))
