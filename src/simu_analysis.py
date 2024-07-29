"""
Module for simulation results postprocessing.
-------------------------------------------------

This module encompass all needed function for simulation analysis. 
The functions are defined as overlays of the methods implemented
in BVPy for domain definitions. 
7 methods are defined :
    - default_tissue_parameters() : Build a list with all 
    geometrical parameter values for artificial tissues.
    - junction_coordinates() : Return a list with all junctions
    coordinates of the lateral walls of the artificial tissues.
    - junction_coordinates_extraction() : Same for real meshes.
    - tension_projection() : Project a given vector field on the 
    lateral walls.
    - vtx_sort_smooth() : Sorts and smoothes a signal.
    - extrema() : Calcul the extrema values of a signal.
    - extrema_processing() : Process extrema values for plotting 
    purposes.

"""

# IMPORTS
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema
from math import sqrt, pi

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
                'l1', 'l2', 'l3', 'angle_j', 'nb_cell', 
                'width_cell', 'corner_radius', 'cell_size_mesh', 
                'length_cell', 'cell_size_mesh', 'upper_angle', 
                'lower_angle', 'cw_thickness'.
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
    """ Calcul the lateral wall coordinates of artificial meshes.
    
    Parameters:
    -----------
        parameters : dict
            Return of default_tissue_parameters().
            - keys : str
                Name of the geoetrical parameters:
                'l1', 'l2', 'l3', 'angle_j', 'nb_cell', 
                'width_cell', 'corner_radius', 'cell_size_mesh', 
                'length_cell', 'cell_size_mesh', 'upper_angle', 
                'lower_angle', 'cw_thickness'.
            - values : float
                The corresponding values of the parameters.
    
    Return:
    -------
        _ : Itarable(Iterable(float))
            The lateral walls coordinates.

    """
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

def junction_coordinates_extraction(filename):
    """ Recovers the measured lateral junction coordinates of real meshes.
    
    Parameters:
    -----------
        filename:string
            The filename of the considered mesh.
    
    Return:
    -------
        junction_coord : Itarable(Iterable(float))
            The lateral walls coordinates.
        xinit : float 
            Origin of the x axis.
        cplate : Iterable(float)
            X position(s) of the cell plate(s).

    """
    xinit = 0

    if filename == '2023-02-22-980v-Calco-Col0-8':
        junction_coord = [[[-10.436, 7.349],[-8.653, 6.897],[-7.051, 7.351]],
                            [[-6.966, 7.342],[-6.270, 6.895],[-2.673, 7.111]],
                            [[-2.587, 7.097],[-2.435, 6.888],[.061, 6.87]],
                            ]
        cplate = [14]
    if filename == '2023-02-22-980v-Calco-Col0-9':
        junction_coord = [[[-10.436, 6.869],[-8.653, 6.418],[-7.051, 6.872]],
                                [[-6.972, 6.865],[-5.184, 6.178],[-3.221, 6.392]],
                                [[-3.144, 6.384],[-2.272, 5.935],[.0523, 6.623]],
                                ]
        cplate = [15]
    if filename == '2023-02-22-980v-Calco-Col0-10':
        junction_coord = [[[-8.799, 6.571],[-7.564, 6.782],[-6.325, 6.333]],
                                [[-6.236, 6.335],[-5.002, 7.268],[-3.223, 6.554],[-2.695, 5.863]],
                                [[-2.598, 5.852],[-0.641, 6.788],[.045, 6.335]],
                                ]
        cplate = [14]
    if filename == '2023-02-22-980v-Calco-Col0-7':
        junction_coord = [[[-8.628, 7.589],[-7.412, 7.833]],
                                [[-7.338, 7.825],[-5.192, 7.137],[-3.957, 7.587]],
                                [[-3.874, 7.588],[-2.814, 7.137],[.0586, 7.35]],
                                ]
        cplate = [17.5]
    if filename == '2023-02-22-980v-Calco-Col0-1':
        junction_coord = [[[-11.16, 8.973],[-10.112, 9.426],[-8.879, 8.736]],
                                [[-8.795, 8.73],[-7.382, 9.185],[-4.689, 7.776]],
                                [[-4.595, 7.775],[-4.079, 8.227],[-1.929, 8.225],[-0.866, 7.536]],
                                [[-0.782, 7.530],[0.06872, 7.771]],
                                ]
        cplate = [0]
    if filename == '2023-02-22-980v-Calco-Col0-3':
        junction_coord = [[[-10.075, 7.29],[-8.308, 7.512],[-7.977, 7.065]],
                                [[-7.89, 7.047],[-6.107, 7.262],[-4.684, 6.812]],
                                [[-4.605, 6.812],[-3.91, 7.022],[-1.93, 6.784],[-1.045, 6.339]],
                                [[-0.972, 6.324],[0.0611, 6.33]],
                                ]
        cplate = [18]
    if filename == '2023-02-22-980v-Calco-Col0-61':
        junction_coord = [[[-10.252, 7.772],[-8.844, 8.228],[-7.426, 7.059]],
                                [[-7.335, 7.05],[-5.196, 7.987],[-3.781, 7.056]],
                                [[-3.689, 7.053],[-2.103, 7.996],[-1.238, 6.824]],
                                [[-1.149, 6.808],[0.06662, 7.051]],
                                ]
        cplate = [19]
    if filename == '2023-02-22-980v-Calco-Col0-62':
        junction_coord = [[[-10.64, 7.587],[-9.772, 8.076]],
                                [[-9.698, 8.051],[-7.371, 6.896],[-5.593, 7.352]],
                                [[-5.507, 7.316],[-4.985, 6.648],[-2.102, 6.634],[-1.413,7.106]],
                                [[-1.327, 7.108],[0.07, 6.628]],
                                ]
        cplate = [22,10]
    if filename == '2023-02-22-980v-Calco-Col0-63':
        junction_coord = [[[-10.622, 6.333],[-9.789, 5.833]],
                                [[-9.701, 5.853],[-8.822, 6.304],[-5.388, 6.056],[-5.064, 5.604]],
                                [[-4.97, 5.609],[-2.641, 6.303],[-1.046, 5.853]],
                                [[-0.978, 5.842],[0.0731, 6.313]],
                                ]
        cplate = [24,10.5]
    if filename == '2023-02-22-980v-Calco-Col0-41':
        junction_coord = [[[-10.083, 6.33],[-8.321, 6.086]],
                                [[-8.237, 6.103],[-7.539, 6.789],[-4.836,7.023],[-4.322, 6.808]],
                                [[-4.243, 6.816],[-1.711, 7.497],[0.053, 7.051]],
                                ]
        cplate = [19]
    if filename == '2023-02-22-980v-Calco-Col0-42':
        junction_coord = [[[-9.523, 6.628],[-8.834, 6.417],[-7.416,6.868]],
                                [[-7.327, 6.863],[-6.272, 5.932],[-3.59, 6.63]],
                                [[-3.511, 6.627],[-1.723, 5.938],[0.057, 6.15]],
                                ]
        cplate = [16.5]
    if filename == '2023-02-22-980v-Calco-Col0-51':
        junction_coord = [[[-7.963, 6.449],[-7.147, 6.237],[-5.719,6.686]],
                                [[-5.645, 6.692],[-4.338, 6.479],[-2.908, 6.806]],
                                [[-2.837, 6.813],[-1.902, 6.717],[-0.592, 7.284]],
                                [[-0.505, 7.289],[0.0463, 6.926]],
                                ]
        cplate = [15.75]

    if filename == '2023-02-22-980v-Calco-Col0-52':
        junction_coord = [[[-7.344, 5.348],[-6.777, 5.033],[-6.09, 5.366]],
                            [[-6.011, 5.371],[-4.709, 5.139],[-3.526, 5.844]],
                            [[-3.445, 5.851],[-2.385, 5.638],[-0.955, 6.086]],
                            [[-0.879, 6.091],[0.038, 5.849]],
                            ]
        cplate = [15.25]

    if filename == '2023-07-27-980v-Calco-Col0-071':
        junction_coord = [[[-10.252, 7.772],[-8.839, 8.225],[-6.510, 7.057]],
                                [[-6.424, 7.049],[-5.364, 7.503],[-2.850, 7.272],[-2.695, 7.064]],
                                [[-2.605, 7.048],[-.461, 7.503],[-0.049, 7.293]],
                                ]
        cplate = [16]

    if filename == '2023-07-27-980v-Calco-Col0-072':
        junction_coord = [[[-10.072, 7.031],[-8.272, 7.496],[-7.053, 7.054]],
                                [[-6.963, 7.055],[-5.908, 7.989],[-3.408, 7.291]],
                                [[-3.315, 7.302],[-3.161, 7.512],[-0.831, 7.744],[-0.047, 7.293]],
                                ]
        cplate = [17]

    if filename == '2023-07-27-980v-Calco-Col0-061':
        junction_coord = [[[-10.261, 7.59],[-8.318, 7.591]],
                                [[-8.242, 7.563],[-7.722, 7.133],[-4.661, 7.135],[-3.586, 7.818]],
                                [[-3.509, 7.826],[-1.544, 6.896],[-0.053, 7.349]],
                                ]
        cplate = [18.5]

    if filename == '2023-07-27-980v-Calco-Col0-062':
        junction_coord = [[[-10.063, 7.585],[-9.379, 7.131],[-7.786, 8.065]],
                                [[-7.698, 8.068],[-6.278, 7.376],[-3.590, 8.068]],
                                [[-3.51, 8.057],[-3.364, 8.099],[-1.008, 7.617],[-0.049, 8.067]],
                                ]
        cplate = [18]

    if filename == '2023-07-27-980v-Calco-Col0-041':
        junction_coord = [[[-10.25, 7.572],[-8.119, 7.132], [-7.609,7.584]],
                                [[-7.523, 7.588],[-5.192, 7.118],[-3.225, 7.589]],
                                [[-3.158, 7.592],[-2.809, 7.355],[-0.467, 7.121], [0.047, 7.328]],
                                ]
        cplate = [17]

    if filename == '2023-07-27-980v-Calco-Col0-042':
        junction_coord = [[[-9.334, 8.067],[-8.654, 7.609],[-7.425, 8.544]],
                                [[-7.335, 8.547],[-5.734, 7.864], [-4.288, 7.379],[-3.234, 8.065]],
                                [[-3.148, 8.068],[-0.457, 7.136],[0.048, 7.347]],
                                ]
        xinit = -9.424
        cplate = [15.5]

    if filename == '2023-07-27-980v-Calco-Col0-031':
        junction_coord = [[[-10.431, 7.107],[-9.382, 6.637],[-7.606, 7.824]],
                                [[-7.518, 7.829],[-5.192, 6.895],[-3.047, 7.825]],
                                [[-2.965, 7.83],[-1.191, 7.132],[-.043, 8.064]],
                                ]
        cplate = [17.5]

    if filename == '2023-07-27-980v-Calco-Col0-032':
        junction_coord = [[[-10.247, 7.053],[-9.377, 7.505],[-6.871, 6.571]],
                                [[-6.79, 6.572],[-5.068, 7.264],[-3.046, 6.57]],
                                [[-2.959, 5.577],[-1.178, 7.747],[-.051, 7.292]],
                                ]
        cplate = [14]

    if filename == '2023-07-27-980v-Calco-Col0-02':
        junction_coord = [[[-8.606, 7.078],[-7.737, 7.75],[-6.511, 7.051]],
                                [[-6.425, 7.055],[-4.647, 7.742],[-2.127, 7.528]],
                                [[-2.047, 7.559],[-0.986, 8.71],[-.055, 8.491]],
                                ]
        xinit = -8.682
        cplate = [12.25]

    if filename == '2023-08-21-980v-Calco-Col0-09':
        junction_coord = [[[-9.363, 8.069],[-7.915, 8.1],[-7.312, 8.07]],
                                [[-7.238, 8.067],[-4.963, 6.892],[-3.529, 7.825]],
                                [[-3.449, 7.83],[-1.399, 7.591]],
                                [[-1.327, 7.585],[-.942, 7.375],[.069, 7.589]],
                                ]
        xinit = -9.431
        cplate = [18.25]

    if filename == '2023-08-21-980v-Calco-Col0-081':
        junction_coord = [[[-10.428, 8.054],[-8.851, 7.851],[-8.157, 8.540]],
                                [[-8.066, 8.549],[-5.914, 7.858],[-4.132, 8.071]],
                                [[-4.044, 8.057],[-3.892, 7.848],[-1.19, 7.899],[.096, 8.069]],
                                ]
        cplate = [19.5]

    if filename == '2023-08-21-980v-Calco-Col0-082':
        junction_coord = [[[-10.258, 7.29],[-8.117, 7.504],[-6.875, 6.815]],
                                [[-6.785, 6.813],[-5.182, 7.745],[-2.677, 7.292]],
                                [[-2.597, 7.292],[-1.724, 7.744],[.053, 7.291]],
                                ]
        cplate = [15.25]

    if filename == '2023-08-21-980v-Calco-Col0-07':
        junction_coord = [[[-10.444, 7.29],[-9.745,6.42],[-7.215, 6.413],[-6.698, 6.861]],
                                [[-6.621, 6.871],[-3.388, 7.135],[-2.688, 7.583]],
                                [[-2.597604, 7.591],[.069, 6.869]],
                                ]
        cplate = [14.75]

    if filename == '2023-08-21-980v-Calco-Col0-061':
        junction_coord = [[[-9.168, 7.83],[-7.215, 7.853],[-6.698, 8.303]],
                                [[-6.609, 8.308],[-5.175, 7.843],[-3.204, 7.855], [-2.87, 8.063]],
                                [[-2.787, 8.071],[-.648, 7.614],[.045, 8.065]],
                                ]
        cplate = [15.]

    if filename == '2023-08-21-980v-Calco-Col0-062':
        junction_coord = [[[-8.249, 8.245],[-6.324, 7.532]],
                                [[-6.236, 7.516],[-4.997, 8.467],[-2.677, 8.01]],
                                [[-2.595, 8.016],[-2.246, 8.241],[.067, 8.711]],
                                ]
        cplate = [14.]

    if filename == '2023-08-21-980v-Calco-Col0-051':
        junction_coord = [[[-9.718, 7.35],[-7.592, 7.588]],
                                [[-7.508, 7.584],[-6.814, 6.891],[-3.945, 7.368],[-3.788, 7.578]],
                                [[-3.699, 7.59],[-1.013, 7.135],[.045, 7.825]],
                                ]
        cplate = [18.5]

    if filename == '2023-08-21-980v-Calco-Col0-052':
        junction_coord = [[[-14.992, 8.069],[-13.763, 7.855],[-12.341, 8.783]],
                                [[-12.26, 8.792],[-9.75, 8.337],[-7.964, 9.026]],
                                [[-7.884, 9.03],[-5.741, 8.336],[-3.23, 9.505]],
                                [[-3.144, 9.509],[-1.721, 8.817],[.057, 9.03]],
                                ]
        cplate = [17.5,34.25]

    cplate = [i * 3/10. for i in cplate]
    if xinit==0:
        xinit = junction_coord[0][0][0] - 0.08
    return junction_coord, xinit, cplate

def field_projection(fenics_vtx, junction_coord, resolution, precision=0):
    """
    Geometrical filtering of the tension and projection on the lateral walls basis. 
    
    Parameters
    ----------
        fenics_vtx : dict(fenics.function)
            Vector field(s) to filter (strain, stress or displacement).
        junction_coord : numpy array
            The coordinates of the caracteristic points representing the lateral 
            walls of the considered mesh.
        resolution : float
            Offset in y applied to the filtration line. 
            Must be between 0 and the cell wall thickness.

    Return
    ------
        vtx_all : Iterable(float))
            Contains the vertices (x position, tension value) of the inner surface 
            of the wall for each segment. Values are projected over the wall axis.

    
    """
    if isinstance(junction_coord[0][0],float):
        junction_coord = [junction_coord]

    vtx_all = {'tangent':[], 'orthogonal':[], 'shear':[], 'energy':[], 'stress':[]}

    for c in junction_coord:
        for j in range(len(c)-1):
            if isinstance(c[j+1][0], float):
                vtx_uu, vtx_uv, vtx_vv, wrk, strss = [], [], [], [], []
                position, mid_strain = fenics_vtx['strain'].geometric_filter(axe='x', threshold=[c[j][0], c[j+1][0]],
                                                            comparator=['>=', '<='],
                                                            return_position=True)
                _, mid_stress = fenics_vtx['stress'].geometric_filter(axe='x', threshold=[c[j][0], c[j+1][0]],
                                                        comparator=['>=', '<='],
                                                        return_position=True)
                
                for pos, strn, strs in zip(position, mid_strain, mid_stress):
                    y_wall = c[j][1] + (c[j+1][1]-c[j][1])/(c[j+1][0]-c[j][0])*(pos[0]-c[j][0]) +precision
                    if abs(pos[1]-y_wall)<=resolution:
                        theta = np.arctan((c[j+1][1]-c[j][1])/(c[j+1][0]-c[j][0]))
                        u = np.array([np.cos(theta), np.sin(theta)])
                        v = np.array([np.sin(theta), -np.cos(theta)])
                        str_uu = np.dot(np.dot(u, strn), u)
                        str_uv = np.dot(np.dot(u, strn), v)
                        str_vv = np.dot(np.dot(v, strn), v)
                        work = np.einsum('ij,ij->',strs, strn)
                        wrk.append((pos[0], work))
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

def extrema(data, pos, type):
    """Computes the extrema of a data set and its position.
    
    Parameters
    ----------
    data: numpy.ndarray(float)
        The data to process.
    pos: numpy.ndarray(float)
        The abscissae corresponding to the data.
        i.e. pos = x and data = y.
    type : str
        if 'max': The maxima are computed.
        if 'min': The minima are computed.
    
    Returns
    -------
    numpy.ndarray(float)
        The extrema of the data series.
    numpy.ndarray(float)
        The corresponding position along the considered axis.
    """
    
    try:
        for x in [data, pos]:
            assert isinstance(x, np.ndarray), f'WARNING: {x} must be a numpy.ndarray.'
        
        assert data.shape[0] == pos.shape[0], f'WARNING: data and pos must have the same size.'
        
        assert type in ('max', 'min'), 'WARNING: Can only compute either max or min.'
        
    except AssertionError as msg:
        print(msg)
        return None
    
    if type=='max':
        xtrm_indices = argrelextrema(data, np.greater)
    else:
        xtrm_indices = argrelextrema(data, np.less)

    return data[xtrm_indices], pos[xtrm_indices]

def extrema_processing(data, pos, type, only_junction_xtrm=False, normalized=False):
    """Computes and process the extrema of a data set and its position.
    
    Parameters
    ----------
    data: numpy.ndarray(float)
        The data to process.
    pos: numpy.ndarray(float)
        The abscissae corresponding to the data.
        i.e. pos = x and data = y.
    type : str
        if 'max': The maxima are computed.
        if 'min': The minima are computed.
    only_junction_xtrm: boolean
        When True select closest extrema to 3WJ position.
    normalized: boolean
        When True normalize extrema distance tp 3Wj according to 
        mean long wall position.
    
    Returns
    -------
    numpy.ndarray(float)
        The extrema of the data series.
    numpy.ndarray(float)
        The corresponding position along the considered axis.
    """
    if normalized:
        x_xtrma = []
        # Normalize extrema position according to mean cell wall position
        for val in pos:
            if val<0:
                x_xtrma.append(-0.75*val/pos[0])
            else:
                x_xtrma.append(1.25*val/pos[-1])
        pos = 100*np.array(x_xtrma)
    
    xtrm_strn, xtrm_pos = extrema(data, pos, type)
    
    if only_junction_xtrm:
        # Extremum sorting & selection according to closest position to 3WJ
        pos_sorted = sorted((e,i) for i,e in enumerate(abs(xtrm_pos)))
        xtrm_strn, xtrm_pos = [xtrm_strn[pos_sorted[0][1]]], [xtrm_pos[pos_sorted[0][1]]]
    
    return xtrm_strn, xtrm_pos