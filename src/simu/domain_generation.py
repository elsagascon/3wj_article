"""
Module for tissue generation.
-------------------------------------------------

This module encompass all needed function for mesh geenration. 
The functions are defined as overlays of the methods implemented
in BVPy for domain definitions. 
3 methods are defined :
    - rectangular_cell()
    - pentagonal_cell()
    - generate_tissue()

"""

# IMPORTS
from bvpy.domains import Rectangle
from bvpy.domains import Disk
import numpy as np
from math import sqrt
from math import pi

def rectangular_cell(length_c, width_c, corner_r=0, x_cell=0, y_cell=0):
    """Generate a rectangular cell.

    Parameters
    ----------
    length_c: float
        Length of the cell.
    width_c: float
        Width of the cell.
    corner_r: float
        Optional (default value is 0).
        Radius of the round corner of the cells.
    x_cell: float
        Optional (default value is 0).
        Horizontal position of the lower left corner of the cell.
    y_cell: float
        Optional (default value 0).
        Vertical position of the lower left corner of the cell.

    Returns
    -------
    cell : CSGDomain
        Data structure encoding for a 2D rectangular cell,
        with a meshing resolution of 0.02.

    Notes
    -----
        * The mesgh resolution is not an argument here because this method
          aims at generating a domain that will be removed from the mesh.
    """
    if corner_r == 0:
        # Rectangular cells construction without round corner
        cell = Rectangle(length=length_c, width=width_c, x=x_cell, y=y_cell,
                         cell_size=.1, dim=2)
    else:
        # Rectangular cells construction
        cell = Rectangle(length=length_c, width=width_c-2*corner_r,
                         x=x_cell, y=y_cell+corner_r, cell_size=.1, dim=2)
        cell += Rectangle(length=length_c-2*corner_r, width=width_c,
                          x=x_cell+corner_r, y=y_cell, cell_size=0.1, dim=2)

        # Round corner construction
        for i in range(2):
            for j in range(2):
                corner = Disk(radius=corner_r,
                              center=[x_cell+corner_r+i*(length_c-2*corner_r),
                                      y_cell+corner_r+j*(width_c-2*corner_r),
                                      0], cell_size=0.02, dim=2)
                cell += corner

    return cell

def pentagonal_cell(l1, l2, theta, width_cell=1, corner_radius=0., center=(0, 0, 0)):
    """Generate a pentagonal cell with round edges.

    Parameters
    ----------
    l1: float
        Length of the upper side adjacent to theta.
    l2: float
        Length of the lower side adjacent to theta.
    theta: float
        Value of the 3 way junction angle.
        Value expected to be between pi/2 and pi.
    width_cell: float
        Optional (default is 1). Width of the cell.
    corner_radius : float
       Optional (default value 0). Radius of the round corner of the cells.
    center: tuple
        3D point position specifying the center position of the main rectangle.
        Default value is [0, 0, 0].

    Returns
    -------
    cell : CSGDomain
        Data Structure defining a 2D pentagonal cell,
        with meshing resolution of .02.

    Notes
    -----
        * The generated domain consists of 3 sub-domains:
            - A main horizontal rectangl; composed of 2 rectangles and 4 disks,
            - Two intersecting rectangles, titled versions of the first one,
              forming the angle theta of the pentagon (i.e. the 3WJ).
    """
    # Parameters
    # Intermediate parameters for the edge rounding
    width_cell_r = width_cell - 2*corner_radius
    l1r = l1 - 2*corner_radius
    l2r = l2 - 2*corner_radius
    # length of the pentagonal cell
    length_cell_r = sqrt(l1r**2+l2r**2 - 2*l1r*l2r*np.cos(theta))
    length_cell = length_cell_r + 2*corner_radius
    
    # Cell construction
    x0, y0, z0 = center

    #### round corners
    rect_r = rectangular_cell(length_c=length_cell, width_c=width_cell, corner_r=corner_radius,
                              x_cell=x0-length_cell/2, y_cell=y0-width_cell/2)
    
    if(theta != pi):
        # Parameters
        # angle of rotation of the upper rectangle
        upper_angle = np.arccos((l1r**2-l2r**2+length_cell_r**2)/(2*l1r*length_cell_r))
        # angle of rotation of the lower rectangle
        lower_angle = np.arccos((l2r**2+length_cell_r**2-l1r**2)/(2*length_cell_r*l2r))
        # distance between theta and the side of the main rectangle
        h = l1r * np.sin(upper_angle) #- corner_radius

        # width of the rectangles forming theta
        width_rect_up = h / np.cos(upper_angle)
        width_rect_low = h / np.cos(lower_angle)

        # Theta forming rectangles
        upper_rect = rectangular_cell(length_c=l1, width_c=width_rect_up,
                                      corner_r=corner_radius,
                                      x_cell=x0+length_cell/2-l1, 
                                      y_cell=y0+width_cell/2-width_rect_up)
        
        upper_rect.rotate([x0+length_cell_r/2, y0+width_cell_r/2, 0], [0, 0, 1],
                          angle=-upper_angle)

        lower_rect = rectangular_cell(length_c=l2, width_c=width_rect_low,
                                      corner_r=corner_radius,
                                      x_cell=x0-length_cell/2, 
                                      y_cell=y0+width_cell/2-width_rect_low)
        lower_rect.rotate(point=(x0-length_cell_r/2, y0+width_cell_r/2, 0),
                          axe=[0, 0, 1],
                          angle=lower_angle)
        # Pentagonal cell
        cell = upper_rect + lower_rect + rect_r
    else:
        cell = rect_r

    return cell

def generate_tissue(l1, l2, angle_j, nb_cell, cw_thickness, nb_layers=2, 
                    width_cell=1, corner_radius=0., cell_size_mesh=0.02):
    """Generate a bvpy domain aimed to represent a tissue with one or two 
    layer(s) of pentagonal cells.
    
    Parameters
    ----------
    l1: float
        Length of the upper side adjacent to the 3 way junction angle.
    l2: float    
        Length of the lower side adjacent to the 3 way junction angle.
    angle_j: float
        Value of the 3 way junction angle. Value must be between pi/2 and pi.
    nb_cell : int
        Number of cells per tissue layer.
    cw_thickness : float
        Thickness of the cell wall.
    corner_radius : float
       Optional (default value 0). Radius of the round corner of the cells.
    nb_layers : int
        Number of layers in the generated tissue. Value should be 1 or 2.
    width_cell : float
        Width of the cells composing the tissue. Default value is 1.
    cell_size_mesh : float
        Optional (default is .02). cell_size argument for the bvpy meshing.

    Result
    ------
        Return a CSGDomain of dimension 2. 
    """
    ### Parameters ###
    # Intermediate parameters for the edge rounding
    l1r = l1 - 2*corner_radius
    l2r = l2 - 2*corner_radius
    
    # length of the pentagonal cell
    length_cell_r = sqrt(l1r**2+l2r**2-(2*l1r*l2r*np.cos(angle_j))) 
    length_cell = length_cell_r + 2*corner_radius
    
    # Angle of rotation of the upper rectangle
    upper_angle_r = np.arccos((l1r**2-l2r**2+length_cell_r**2)/(2*l1r*length_cell_r))
    # Angle of rotation of the lower rectangle
    lower_angle_r = np.arccos((l2r**2+length_cell_r**2-l1r**2)/(2*length_cell_r*l2r))
    
    # thickness of the cell wall near the 3WJ
    t = (cw_thickness + corner_radius)*np.cos(upper_angle_r)-corner_radius
    
    # distance between the angle of the junction and the side of the main rectangle
    h = l1r*np.sin(upper_angle_r) #- corner_radius 
    
    ### Tissue construction
    tissue = Rectangle(length = (nb_cell-1)*(length_cell+cw_thickness)+cw_thickness, 
                       width = nb_layers*(width_cell+cw_thickness)+h+t, 
                       cell_size=cell_size_mesh, clear = True, dim = 2)

    ### Cell rows construction
    for i in range(nb_cell+1):
        xi = i*(length_cell+cw_thickness) + cw_thickness + length_cell/2
        yi = width_cell/2+cw_thickness

        ## Pentagonal cells construction
        # First cell
        first_cell = pentagonal_cell(l1=l1, l2=l2, theta=angle_j, width_cell=width_cell, 
                                           corner_radius=corner_radius, center=(xi,yi,0))
        tissue -= first_cell # First cell extrusion

        # Second cell
        if (nb_layers==2):
            x=-(np.cos(upper_angle_r)*l1r + cw_thickness/2 + corner_radius)
            y=width_cell + h + t
            second_cell = pentagonal_cell(l1=l1, l2=l2, theta=angle_j, 
                                                width_cell=width_cell, 
                                                corner_radius=corner_radius, 
                                                center=(xi+x,yi+y,0))
            second_cell.rotate([xi+x,yi+y,0], [0,0,1], angle=pi)
            tissue -= second_cell # Second cell extrusion

    return tissue