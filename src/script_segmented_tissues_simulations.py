"""
Simulations on root meshes from segmented images.
-------------------------------------------------

This script aims to reproduce the BVP instanciation & resolution
set on the notebook segmented_soot_simulations.ipynb.
The goal is to run in one process the simulations for all meshes
extracted from segmented roots.
"""

# IMPORTS
import os
from glob import glob

from bvpy import BVP
from bvpy.utils.visu import plot
from bvpy.boundary_conditions import (dirichlet, NormalNeumann, Boundary)
from bvpy.vforms import HyperElasticForm
from bvpy.utils.io import save

from utils import write_tensor_field, read_2D

# MAIN FUNCTION
def run_simulations_real_root(dirname, filename, saving=True,
                              pressure=-10, tension=0.2, precision=5e-2):
    ### A- Custom domain generation
    path = f'{dirname}/{filename}.ply'
    tissue_2d = read_2D(path, dim=2)
    plot(tissue_2d)
    print(tissue_2d.info())

    ### B- Boundary conditions definition 
    xmax = tissue_2d.mesh.coordinates()[:, 0].max()
    xmin = tissue_2d.mesh.coordinates()[:, 0].min()
    ymax = tissue_2d.mesh.coordinates()[:, 1].max()
    ymin = tissue_2d.mesh.coordinates()[:, 1].min()

    left_border = Boundary(f'near(x, {xmin}, {precision})')
    right_border = Boundary(f'near(x, {xmax}, {precision})')
    bottom_border = Boundary(f'near(y, {ymin}, {precision})')
    top_border = Boundary(f'near(y, {ymax}, {precision})')

    all_borders = Boundary('all')
    inner_border = all_borders & ~ left_border & ~ right_border & ~ bottom_border & ~ top_border


    traction = [dirichlet(-tension, left_border, subspace=0),
                dirichlet(tension, right_border, subspace=0),
                dirichlet(-2*tension, bottom_border, subspace=1),
                dirichlet(2*tension, top_border, subspace=1),
                NormalNeumann(pressure, inner_border),
                ]

    ### C- Problem assembly and resolution
    elastic_response = HyperElasticForm(young=1000, poisson=0.5, source=[0, 0], plane_stress=True)
    stretching = BVP(tissue_2d, elastic_response, traction)
    print(stretching.info())

    SOLVER_PARAMETERS = {'krylov_solver': {'absolute_tolerance': 1E-13,
                        'relative_tolerance': 1E-12,
                        'maximum_iterations': 1000,
                        'error_on_nonconvergence': True,
                        },
                        'preconditioner': 'default',
                        'linear_solver': 'superlu', # 'mumps' can be used to speed up calculations (without running parameter exploration)
                        'maximum_iterations': 1000,
                        'line_search': 'basic', #bt
                        'absolute_tolerance': 1e-9,
                        'relative_tolerance': 1e-9,
                        'report': True}
    stretching.solve(**SOLVER_PARAMETERS)

    plot(stretching.solution, size= 100)
    fenics_displacement = stretching.solution
    fenics_strain = elastic_response.strain(fenics_displacement)
    fenics_stress = elastic_response.stress(fenics_displacement)

    ### D- Solution saving
    save_path = "../data/results/segmented_tissues/" + filename + '/'

    if not os.path.isdir(save_path):
            os.makedirs(save_path)

    data = {'displacement': fenics_displacement,
            'stress': fenics_stress,
            'strain': fenics_strain}

    if saving:
        for name, value in data.items():
            name_map = filename + '_' + name + '_map.xdmf'
            name_tnsr = filename + '_' + name + '.xdmf'

            save(value, save_path + name_map)
            write_tensor_field(value, save_path + name_tnsr, name)

# RUN THE SIMULATIONS
dirname = '../data/data/real_tissues'
filenames = []
for subfolder in glob(dirname+"*/", recursive = True):
    for fic in glob(f'{subfolder}/*.ply'):
        filenames.append(fic[len(dirname):-4])

for file in filenames:
    print(file)
    run_simulations_real_root(dirname, file, saving=True)