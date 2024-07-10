import os
import numpy as np
from math import pi

from bvpy import BVP
from bvpy.utils.visu import plot, set_renderer
from bvpy.vforms import LinearElasticForm,HyperElasticForm
from bvpy.boundary_conditions import (dirichlet, NormalNeumann, Boundary)
from bvpy.utils.io import save

from utils import write_tensor_field
from domain_generation import generate_tissue_pent_round, generate_tissue_pent_round_double3WJ

def set_bvproblem(domain, vform, pressure=10, tension=0.2):
    """ Set a Boundary-Value Problem.

    Parameters
    ----------
    domain: subclass of :class:`AbstractDomain<bvpy.domains.abstract.AbstractDomain>`
        Integration domain, described by both a geometry and a mesh of dimension 2.
    vform: subclass of :class:`AbstractVform<bvpy.vform.abstract.AbstractVform>`
        Variational form to solve. Encompass the type(s) of Finite Elements
        to consider.
    pressure:float
        Value for cytosolic pressure. These forces are implement as 
        Neuman BC. Default value is set to 10, value should be positive. 
    tension:float
        Value for apico-basal and lateral traction forces. These forces 
        are implement as Dirichlet BC. Default value is set to 0.2.
    
    Return
    ------
    bvp: BVP
        The implemented boundary-value problem including the domain, vform and BC.

    """
    # - Boundary conditions implementation
    # -- Parameters instanciation
    xmax_t = domain.mesh.coordinates()[:, 0].max()
    xmin_t = domain.mesh.coordinates()[:, 0].min()

    ymax_t = domain.mesh.coordinates()[:, 1].max()
    ymin_t = domain.mesh.coordinates()[:, 1].min()
    
    # # -- Borders definition
    # precision = 5e-2
    # left_border = Boundary(f'near(x, {xmin_t}, {precision})')
    # right_border = Boundary(f'near(x, {xmax_t}, {precision})')
    # bottom_border = Boundary(f'near(y, {ymin_t}, {precision})')
    # top_border = Boundary(f'near(y, {ymax_t}, {precision})')
    
    
    left_border = Boundary(f'near(x, {xmin_t})')
    right_border = Boundary(f'near(x, {xmax_t})')
    bottom_border = Boundary(f'near(y, {ymin_t})')
    top_border = Boundary(f'near(y, {ymax_t})')
                          
    all_borders = Boundary('all')
    inner_border = all_borders & ~ left_border & ~ right_border & ~ bottom_border & ~ top_border

    # -- Boundary conditions in a Dolfin/FEniCS-readable format
    traction = [dirichlet(-tension, left_border, subspace=0),
                dirichlet(tension, right_border, subspace=0),
                dirichlet(-2*tension, bottom_border, subspace=1),
                dirichlet(2*tension, top_border, subspace=1),
                NormalNeumann(-pressure, inner_border)]
    
    # - BVP assembly
    bvp = BVP(domain, vform, traction)
    return bvp

def parameter_space_exploration_geometry(tissue_parameters, double_3WJ=False, symetric=False,
                                         show_results=False, save_result=False, save_path=None,**kwargs):
    """Exploration of the geometrical parameters for the domain definiton (i.e. pentagonal tissue). 
   
    Parameters
    ----------
    tissue_parameters : dict
        Cell geometry parameter(s) being tested. The key argument should
        be the parameter name and the corresponding value a list of various 
        values assigned to tested parameter(s). See notes for details.
    double_3WJ: bool
        Wether to generate a gemetry with to adjacent 3WJ. 
    symetric : bool
        Wether to position the 3WJ at a mid-distance to both cell edges.
    show_results : bool
        Optional (default is False). If True, a visual representation
        of the solution is plotted and various parameters are displayed.
    save_result : bool
        Optional (default is False). If True, save the simulation results.
    save_path : str
        Optional (default is None). Where to write the results.


    Returns
    -------
        simu_results : dict
            - keys : str
                Name of the computed solutions:
                'displacement', 'strain' & 'stress'.
            - values : list(fenics.Functions)
                The corresponding fenics.Functions computed for
                each considered values of the parameters.
    
    Notes
    -----
        * The 'tissue_parameters' key argument must be a parameter of the tissue 
        construction function such as:
            - l1
            - l2
            - angle_j
            - nb_cell
            - cw_thickness
            - width_cell
            - corner_radius
            - cell_size_mesh
    
    """
    # Dictionnaries implementation for saving the results
    displacement = {}
    strain = {}
    stress = {}

    simu_results = {}  # output
    
    for key, values in tissue_parameters.items():
        for val in values:
            parameter = {key: val}
            ### Domain parameters
            # Tissue generation
            tissue = set_mesh(parameter=parameter,double_3WJ=double_3WJ,symetric=symetric)
            #plot(tissue)
            
            # Variational form instanciation
            # elastic_response = LinearElasticForm(young=1000,
            #                                      poisson=0.5,
            #                                      source=[0, 0],
            #                                      plane_stress=True)
            elastic_response = HyperElasticForm(young=1000,
                                                poisson=0.5,
                                                source=[0, 0],
                                                plane_stress=True)

            # Problem assembly and resolution
            tension = kwargs.get('tension',0.15)
            elastic_problem = set_bvproblem(tissue, elastic_response, tension=tension)
            elastic_problem.info()

            SOLVER_PARAMETERS = {'krylov_solver': {'absolute_tolerance': 1E-13,
                                                    'relative_tolerance': 1E-12,
                                                    'maximum_iterations': 1000,
                                                    'error_on_nonconvergence': True},
                                'preconditioner': 'default',
                                'linear_solver': 'superlu', # 'mumps' can be used to speed up calculations (without running parameter exploration)
                                'maximum_iterations': 1000,
                                'line_search': 'basic', #bt
                                'absolute_tolerance': 1e-9,
                                'relative_tolerance': 1e-9,
                                'report': True}
            elastic_problem.solve(**SOLVER_PARAMETERS)
            
            # Result visualization
            if show_results == True:
                plot(elastic_problem.solution, size=3)

            # Computing fields of interest
            fenics_displacement = elastic_problem.solution
            fenics_strain = elastic_response.strain(fenics_displacement)
            fenics_stress = elastic_response.stress(fenics_displacement)
            
            displacement[val] = fenics_displacement
            strain[val] = fenics_strain
            stress[val] = fenics_stress
            
            # Result saving
            if save_result == True:
                data = {'displacement': fenics_displacement,
                        'stress': fenics_stress,
                        'strain': fenics_strain}        
                if save_path is not None:
                    result_path = save_path
                else:
                    result_path = os.getcwd()
                
                if result_path[-1] != '/':
                    result_path += '/'
                
                if not os.path.isdir(result_path):
                        os.mkdir(result_path)
                
                title = '_' + key + f'_{val:.3f}'
                
                for name, value in data.items():
                    name_map = name + '_map' + title +'.xdmf'
                    name_tnsr = name + title + '.xdmf'
                    save(value, result_path + name_map)
                    write_tensor_field(value, result_path + name_tnsr, name)
        
        simu_results['displacement'] = displacement
        simu_results['strain'] = strain
        simu_results['stress'] = stress

    return simu_results

def parameter_space_exploration_loading(mechanical_parameters,
                                        xtension=True, ytension=True, nopressure=False,
                                        show_results=False, save_result=False, save_path=None):
    """Exploration of the mechanical parameters for the domain definiton 
    (i.e. pentagonal tissue). 
   
    Parameters
    ----------
    mechanical_parameters : dict
        Mechanical parameter(s) being tested. The key argument should be
        the parameter name and the corresponding value a list of various 
        values assigned to tested parameter(s). See notes for details.
    show_results : bool
        Optional (default is False). If True, a visual representation
        of the solution is plotted and various parameters are displayed.
    save_result : bool
        Optional (default is False). If True, save the simulation results.
    save_path : str
        Optional (default is None). Where to write the results.

    Returns
    -------
        simu_results : dict
            - keys : str
                Name of the computed solutions:
                'displacement', 'strain' & 'stress'.
            - values : list(fenics.Functions)
                The corresponding fenics.Functions computed for
                each considered values of the parameters.
    
    Notes
    -----
        * The 'mechanical_parameters' key argument must be a parameter of the 
        mechanical simulation such as:
            - young
            - poisson
            - pressure
            - tension
    
    """
    # Dictionnaries implementation for saving the results
    displacement = {}
    strain = {}
    stress = {}

    simu_results = {}  # output
    
    for key, values in mechanical_parameters.items():
        for val in values:
            parameter = {key: val}
            
            # Tissue generation
            tissue = generate_tissue_pent_round(l1=1.25, 
                                                l2=0.75, 
                                                angle_j=132/180*pi, 
                                                nb_cell=4, 
                                                cw_thickness=0.05, 
                                                width_cell=4, 
                                                corner_radius=0.05, 
                                                cell_size_mesh=0.015)

            tissue.discretize()
            #tissue.info()
            #plot(tissue)

            # Variational form instanciation
            young = parameter.get('young', 1000)
            poisson = parameter.get('poisson', 0.5)
            # elastic_response = LinearElasticForm(young=young,
            #                                      poisson=poisson,
            #                                      source=[0, 0],
            #                                      plane_stress=True)
            
            elastic_response = HyperElasticForm(young=young,
                                                poisson=poisson,
                                                source=[0, 0],
                                                plane_stress=True)
            # Boundary conditions 
            ## Boudaries definition
            xmax_t = tissue.mesh.coordinates()[:, 0].max()
            xmin_t = tissue.mesh.coordinates()[:, 0].min()

            ymax_t = tissue.mesh.coordinates()[:, 1].max()
            ymin_t = tissue.mesh.coordinates()[:, 1].min()

            left_border = Boundary(f'near(x, {xmin_t})')
            right_border = Boundary(f'near(x, {xmax_t})')
            bottom_border = Boundary(f'near(y, {ymin_t})')
            top_border = Boundary(f'near(y, {ymax_t})')

            all_borders = Boundary('all')
            inner_border = all_borders & ~ left_border & ~ right_border\
                & ~ bottom_border & ~ top_border
            ## Boundary conditions implementation
            pressure = parameter.get('pressure', 1000)
            tension = parameter.get('tension', 0.15)
            print(f'pressure : {pressure}, tension : {tension}')

            traction = [NormalNeumann(-pressure, inner_border),
                        dirichlet(-tension, left_border, subspace=0),
                        dirichlet(tension, right_border, subspace=0),
                        dirichlet(-2*tension, bottom_border, subspace=1),
                        dirichlet(2*tension, top_border, subspace=1)]
            if nopressure or pressure==0:
                traction.pop(0)
            if ytension==False:
                traction.pop(-2)
                traction.pop(-1)
            if xtension==False or tension==0:
                traction.pop(2)
                traction.pop(1)

            # Problem assembly and resolution
            stretching = BVP(tissue, elastic_response, traction)
            # stretching.info()
            
            stretching.solve()
            
            # Result visualization
            if show_results == True:
                set_renderer('notebook')
                plot(stretching.solution, size=3)


            # Computing fields of interest
            fenics_displacement = stretching.solution
            fenics_strain = elastic_response.strain(fenics_displacement)
            fenics_stress = elastic_response.stress(fenics_displacement)
            
            displacement[val] = fenics_displacement
            strain[val] = fenics_strain
            stress[val] = fenics_stress
            
            # Result saving
            if save_result == True:
                data = {'displacement': fenics_displacement,
                        'stress': fenics_stress,
                        'strain': fenics_strain}        
                if save_path is not None:
                    result_path = save_path
                else:
                    result_path = os.getcwd()
                
                if result_path[-1] != '/':
                    result_path == '/'
                
                if not os.path.isdir(result_path):
                        os.mkdir(result_path)
                
                title = '_' + key + f'_{abs(val)}'
                
                for name, value in data.items():
                    name_map = name + '_map' + title
                    name_tnsr = name + title + '.xdmf'
                    save(value, result_path + name_map)
                    write_tensor_field(value, result_path + name_tnsr, name)
                    
        simu_results['displacement'] = displacement
        simu_results['strain'] = strain
        simu_results['stress'] = stress

    return simu_results

def set_mesh(parameter,double_3WJ=False,symetric=False):
    if double_3WJ:
        tissue = generate_tissue_pent_round_double3WJ(l1=parameter.get('l1', 0.75),
                                                        l2=parameter.get('l2', 1.25),
                                                        angle_j=parameter.get('angle_j', pi*114/180), 
                                                        nb_cell=parameter.get('nb_cell', 4), 
                                                        cw_thickness=parameter.get('cw_thickness', 0.05),
                                                        l3=parameter.get('l3',1.2), 
                                                        width_cell=parameter.get('width_cell', 4), #2.75
                                                        corner_radius=parameter.get('corner_radius', 0.05), 
                                                        cell_size_mesh=parameter.get('cell_size_mesh', 0.015))
    else:
        if symetric:
            l1=l2=parameter.get('l1', 1.25)
        else:
            l1=parameter.get('l1', 1.25)
            l2=parameter.get('l2', 0.75)
        tissue = generate_tissue_pent_round(l1=l1,l2=l2,
                                            angle_j=parameter.get('angle_j', pi*132/180), 
                                            nb_cell=parameter.get('nb_cell', 4), 
                                            cw_thickness=parameter.get('cw_thickness', 0.05), 
                                            width_cell=parameter.get('width_cell', 4), #2.75
                                            corner_radius=parameter.get('corner_radius', 0.05), 
                                            cell_size_mesh=parameter.get('cell_size_mesh', 0.015))

    tissue.discretize()
    return tissue

# cwd = os.getcwd()
# result_path = cwd[:-12] + 'data/results/2406_pentagonal_tissue_hyperelastic/' 

# junction = {'angle_j': pi*np.linspace(116/180, 1, 5)}
# print([np.degrees(angle) for _, angle in junction.items()])
# # test_3WJ_angle_sym = parameter_space_exploration_geometry(junction, symetric=True,
# #                                                           show_results=True, 
# #                                                           save_result=True,
# #                                                           save_path=result_path+'/3WJ_angle/symetric_tissue/')
# test_3WJ_angle_asym = parameter_space_exploration_geometry(junction, 
#                                                             show_results=True, 
#                                                             save_result=True, 
                                                            # save_path=result_path+'3WJ_angle/asym_tissue/')

# junction = {'l1': np.linspace(0.75, 1.75, 5)}
# test_3WJ_position = parameter_space_exploration_geometry(junction,
#                                                          show_results=True, 
#                                                          save_result=True, 
#                                                          save_path=result_path+'3WJ_position/')