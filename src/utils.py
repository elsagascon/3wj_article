"""
Module for basic data management.
-----------------------------------------------------

This module encompass needed functions for saving and
reading calculated vector fields. It also comprises a 
method for building a 2D fenics mesh from disk.

3 methods are defined :
    - write_tensor_field()
    - read_tensor_field()
    - read_2D()
"""
## IMPORTS
import numpy as np
from bvpy.domains import CustomDomain

import meshio as mio
import fenics as fe


# We gather here the solver parameters that will be used, by default, in all
# simulations:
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


def write_tensor_field(fnx_tnsr_fld, path, name='tensor'):
    """Writes a tensor fenics.Function in a way that enables its reloading.
    
    Parameters
    ----------
    fnx_tnsr_fld : fenics.Function
        The tensor field to save.
    path : str
        The saving location. The file extention should be '.xdmf'
    name : str
        Optional (default is 'tensor'). The name of the field 
        within the file.
    
    Returns
    -------
    None
    """
    
    with fe.HDF5File(fe.MPI.comm_world, path, 'w') as f:

        mesh = fnx_tnsr_fld.function_space().mesh()
        func_space = fnx_tnsr_fld.function_space()
        tensor = fe.project(fnx_tnsr_fld, func_space)

        f.write(tensor, name)
        f.write(mesh, 'mesh')

def read_tensor_field(path, name='tensor'):
    """Reads an '.xdmf' file that contains a fenics tensor field.
    
    Parameters
    ----------
    path : str
        The file location. The file extention should be '.xdmf'
    name : str
        Optional (default is 'tensor'). The name of the field 
        to read within the file.
    
    Returns
    -------
    fe.Function
        The fenics.Function containing the tensor field of interest.
    """
    
    with fe.HDF5File(fe.MPI.comm_world, path, 'r') as f:
    
        mesh = fe.Mesh()
        f.read(mesh, 'mesh', True)
        func_space = fe.TensorFunctionSpace(mesh, 'DG', 0)
        fnx_tnsr_fld = fe.Function(func_space)
        
        f.read(fnx_tnsr_fld, name)
        
        return fnx_tnsr_fld

def read_2D(path, **kwargs):
    """Convert a mesh recorded on disk into a fenics one.
    This is a modified version of CustomDomain.read() in order to 
    allow mesh dimension modifications.

    Parameters
    ----------
    path : str
        The location of the mesh file to convert.
    
    Other parameters
    ----------
    dim : int
        The mesh dimension.


    Notes
    -----
    * Gmsh is not involved in the domain production workflow.
    * The required format is `.ply`

    """
    mesh_io = mio.read(path)
    _, d = mesh_io.points.shape
    
    dim = kwargs.get('dim', d)
    cell_size = kwargs.get('cell_size', 1)
    
    if(dim<d):
        points= mesh_io.points
        points = np.delete(points, obj=2, axis=1) # Remove z coords
    else:
        points = mesh_io.points[:, :d]
    cells = mesh_io.cells_dict["triangle"]

    return CustomDomain(points, cells, cell_size=cell_size, dim=dim)