from bvpy.domains import Rectangle
from bvpy.domains import Disk
import numpy as np
from math import sqrt
from math import pi


def generate_tissue(length_cell, width_cell, nb_cell, nb_layers, layer_shift,
                    cw_thickness, corner_radius=0, cell_size_mesh=0.02):
    """Generate a tissue with rectangular cell layers.

    Parameters
    ----------
    length_cell : float
        Length of the cells composing the tissue.
    width_cell : float
        Width of the cells composing the tissue.
    nb_cell : int
        Number of cells per tissue layer.
    nb_layers : int
        Number of layers in the generated tissue.
    layer_shift : float
        Value of the shift between two cell from two adjacent layers.
        Expected value between 0 to 1.0: percentage of the cell length.
    cw_thickness : float
        Thickness of the cell wall.
    corner_radius : float
       Optional (default value 0). Radius of the round corner of the cells.
    cell_size_mesh : float
        Optional (default value .02). cell_size argument for the bvpy meshing.

    Returns
    -------
    tissue :  CSGDomain
        Data structure representing the 2D tissue to study.

    """
    # Tissue construction
    tissue = Rectangle(length=nb_cell*(length_cell+cw_thickness),
                       width=nb_layers*(width_cell+cw_thickness)+cw_thickness,
                       cell_size=cell_size_mesh, clear=True, dim=2)

    # Cell rows construction
    for n in range(nb_layers):
        for i in range(nb_cell + 1):
            xi = i * (length_cell + cw_thickness) + 0.5 * cw_thickness\
                - n * layer_shift * (length_cell + cw_thickness)
            yi = n * (width_cell + cw_thickness) + cw_thickness

            # Rectangular cells construction
            cell = rectangular_cell(length_c=length_cell, width_c=width_cell,
                                    corner_r=corner_radius,
                                    x_cell=xi, y_cell=yi)

            # Cell extrusion
            tissue -= cell

    return tissue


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


def generate_asymetrical_tissue(length_cell, width_cell, nb_cell, nb_layers,
                                layer_shift, cw_thickness,
                                corner_radius=0, cell_size_mesh=0.02,
                                asymetrical_tissue=False,
                                asym_position=[0, 0], asym_length=0.):
    """Generate a tissue with asymetrical rectangular cells.

    Parameters
    ----------
    length_cell : float
        Length of the cells composing the tissue.
    width_cell : float
        Width of the cells composing the tissue.
    nb_cell : int
        Number of cells per tissue layer.
    nb_layers : int
        Number of layers in the generated tissue.
    layer_shift : float
        Value of the shift between two cell from two adjacent layers.
        Expected value between 0 to 1.0,
        considered as a percentage of the cell length.
    cw_thickness : float
        Thickness of the cell wall.
    corner_radius : float
       Optional (default is 0). Radius of the round corner of the cells.
    asymetrical_tissue : boolean
        Optional (default is False).
        If True the generated tissue will be assymetrical.
    asym_position : list dim 2
        Optional (default is [0, 0]). Position of the different cell.
        First list element = layer & second = cell.
    asym_length : float
        Optional (default is 0). Length of the different cell.
    cell_size_mesh : float
        Optional (default value 0.02). cell_size argument for the bvpy meshing.

    Returns
    -------
    tissue : CSGDomain
        Data structure representing the 2D tissue to study.

    """
    # Tissue construction
    if (asym_position[0] == 0 and asymetrical_tissue):
        length_tissue = (nb_cell - 1) * (length_cell + cw_thickness)\
                        + asym_length + cw_thickness
    else:
        length_tissue = nb_cell * (length_cell + cw_thickness)

    tissue = Rectangle(length=length_tissue,
                       width=nb_layers*(width_cell+cw_thickness)+cw_thickness,
                       cell_size=cell_size_mesh, clear=True, dim=2)

    # Cell rows construction
    for n in range(nb_layers):
        asym_shift = 0
        for i in range(nb_cell+2):
            xi = i * (length_cell + cw_thickness) + 1/2. * cw_thickness\
                - n * layer_shift * (length_cell + cw_thickness) + asym_shift
            yi = n * (width_cell + cw_thickness) + cw_thickness

            # Rectangular cells construction
            if (n == asym_position[0] and i == asym_position[1]
                    and asymetrical_tissue):

                cell = rectangular_cell(length_c=asym_length,
                                        width_c=width_cell,
                                        corner_r=corner_radius,
                                        x_cell=xi, y_cell=yi)

                asym_shift += asym_length - length_cell

            else:
                cell = rectangular_cell(length_c=length_cell,
                                        width_c=width_cell,
                                        corner_r=corner_radius,
                                        x_cell=xi, y_cell=yi)

            # Cell extrusion
            tissue -= cell

    return tissue


def generate_tissue_pent_round(l1, l2, angle_j, nb_cell, cw_thickness, nb_layers=2, 
                               width_cell=1, corner_radius=0., cell_size_mesh=0.02):
    """Generate a bvpy domain aimed to represent a tissue with one or two layer(s) 
    of pentagonal cells.
    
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
        Number of layers in the generated tissue. For now, value should be 1 or 2.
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
    
    #thickness of the cell wall near the 3WJ
    t = (cw_thickness + corner_radius)*np.cos(upper_angle_r)-corner_radius
    #distance between the angle of the junction and the side of the main rectangle
    h = l1r*np.sin(upper_angle_r) #- corner_radius 
    
    
    ### Tissue construction ###
    tissue = Rectangle(length = (nb_cell-1)*(length_cell+cw_thickness)+cw_thickness, 
                       width = nb_layers*(width_cell+cw_thickness)+h+t, 
                       cell_size=cell_size_mesh, clear = True, dim = 2)

    ### Cell rows construction

    for i in range(nb_cell+1):
        xi = i*(length_cell+cw_thickness) + cw_thickness + length_cell/2
        yi = width_cell/2+cw_thickness

        ## Pentagonal cells construction
        # First cell
        first_cell = pentagonal_cell_round(l1=l1, l2=l2, theta=angle_j, width_cell=width_cell, 
                                           corner_radius=corner_radius, center=(xi,yi,0))

        tissue -= first_cell # First cell extrusion

        # Second cell
        if (nb_layers==2):
            x=-(np.cos(upper_angle_r)*l1r + cw_thickness/2 + corner_radius)
            y=width_cell + h + t
            second_cell = pentagonal_cell_round(l1=l1, l2=l2, theta=angle_j, width_cell=width_cell, 
                                                corner_radius=corner_radius, center=(xi+x,yi+y,0))
            second_cell.rotate([xi+x,yi+y,0], [0,0,1], angle=pi)

            tissue -= second_cell # Second cell extrusion


    return tissue

def generate_tissue_pent_round_double3WJ(l1, l2, angle_j, nb_cell, cw_thickness, l3=0, nb_layers=2, 
                                         width_cell=1, corner_radius=0., cell_size_mesh=0.02):
    """Generate a bvpy domain aimed to represent a tissue with one or two layer(s) 
    of pentagonal cells.
    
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
    l3: float
        Length of the cell wall segment between the to adjacent 3WJ. 
        Default value is set to 0.
    corner_radius : float
       Optional (default value 0). Radius of the round corner of the cells.
    nb_layers : int
        Number of layers in the generated tissue. For now, value should be 1 or 2.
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
    
    #thickness of the cell wall near the 3WJ
    t = (cw_thickness + corner_radius)*np.cos(upper_angle_r)-corner_radius
    #distance between the angle of the junction and the side of the main rectangle
    h = l1r*np.sin(upper_angle_r) #- corner_radius 
    
    
    ### Tissue construction ###
    tissue = Rectangle(length = (nb_cell-1)*(length_cell+cw_thickness)+cw_thickness+l3, 
                       width = nb_layers*(width_cell+cw_thickness)+h+t, 
                       cell_size=cell_size_mesh, clear = True, dim = 2)

    ### Cell rows construction
    for i in range(nb_cell+1):
        if i ==1:
            xi = i*(length_cell+cw_thickness) + cw_thickness + length_cell/2
            yi = width_cell/2+cw_thickness

            ## Pentagonal cells construction
            # First cell
            first_cell = pentagonal_cell_round_double3WJ(l1=l1, l2=l2, l3=l3, theta=angle_j, width_cell=width_cell, 
                                            corner_radius=corner_radius, center=(xi,yi,0))
            tissue -= first_cell # First cell extrusion

            # Second cell
            if (nb_layers==2):
                x=-(np.cos(upper_angle_r)*l1r + cw_thickness/2 + corner_radius)
                y=width_cell + h + t
                second_cell = pentagonal_cell_round(l1=l1, l2=l2, theta=angle_j, width_cell=width_cell, 
                                                    corner_radius=corner_radius, center=(xi+x,yi+y,0))
                second_cell.rotate([xi+x,yi+y,0], [0,0,1], angle=pi)
                tissue -= second_cell # Second cell extrusion
                
                y=width_cell/2. + h + t + corner_radius/2.
                # x=-np.cos(upper_angle_r)*l1r + cw_thickness + corner_radius/2.
                x+=(length_cell/2+cw_thickness)
                third_cell = rectangular_cell(length_c=l3-cw_thickness, 
                                              width_c=width_cell-corner_radius/2., corner_r=corner_radius,
                                              x_cell=xi+x, y_cell=yi+y)
                tissue -= third_cell # Second cell extrusion
        
        else:
            xi = i*(length_cell+cw_thickness) + cw_thickness + length_cell/2
            if i >1:
                xi += l3
            yi = width_cell/2+cw_thickness
            ## Pentagonal cells construction
            # First cell
            first_cell = pentagonal_cell_round(l1=l1, l2=l2, theta=angle_j, width_cell=width_cell, 
                                            corner_radius=corner_radius, center=(xi,yi,0))
            tissue -= first_cell # First cell extrusion
                
            # Second cell
            if (nb_layers==2):
                x=-(np.cos(upper_angle_r)*l1r + cw_thickness/2 + corner_radius)
                y=width_cell + h + t
                second_cell = pentagonal_cell_round(l1=l1, l2=l2, theta=angle_j, width_cell=width_cell, 
                                                    corner_radius=corner_radius, center=(xi+x,yi+y,0))
                second_cell.rotate([xi+x,yi+y,0], [0,0,1], angle=pi)
                tissue -= second_cell # Second cell extrusion

    return tissue



def pentagonal_cell_round_double3WJ(l1, l2, l3, theta, width_cell=1, 
                                    corner_radius=0., center=(0, 0, 0)):
    """Generate a pentagonal cell with round edges.

    Parameters
    ----------
    l1: float
        Length of the upper side adjacent to theta.
    l2: float
        Length of the lower side adjacent to theta.
    l3: float
        Length of the cell wall segment between the to adjacent 3WJ. 
        Default value is set to 0.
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
    rect_r = rectangular_cell(length_c=length_cell+l3, width_c=width_cell, corner_r=corner_radius,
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
        lower_rect = rectangular_cell(length_c=l2, width_c=width_rect_low,
                                      corner_r=corner_radius,
                                      x_cell=x0-length_cell/2, 
                                      y_cell=y0+width_cell/2-width_rect_low)

        lower_rect.rotate(point=(x0-length_cell_r/2, y0+width_cell_r/2, 0),
                          axe=[0, 0, 1],
                          angle=lower_angle)
        
        upper_rect = rectangular_cell(length_c=l1, width_c=width_rect_up,
                                      corner_r=corner_radius,
                                      x_cell=x0+length_cell/2-l1+l3, 
                                      y_cell=y0+width_cell/2-width_rect_up)

        upper_rect.rotate([x0+length_cell_r/2+l3, y0+width_cell_r/2, 0], [0, 0, 1],
                          angle=-upper_angle)
        rect_r += lower_rect
        rect_r += upper_rect
        if l3 !=0:
            middle_rect = rectangular_cell(length_c=l3+3/2.*corner_radius, width_c=h,
                                            corner_r=corner_radius,
                                            x_cell=x0+length_cell/2-l1*np.cos(upper_angle), 
                                            y_cell=y0+width_cell/2)

            rect_r += middle_rect

    return rect_r


def pentagonal_cell_round(l1, l2, theta, width_cell=1, corner_radius=0., center=(0, 0, 0)):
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