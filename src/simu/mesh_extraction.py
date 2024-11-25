"""
Module for simulation results postprocessing.
-------------------------------------------------

This module encompass all needed functions in order to generate
meshes from confocal images of root cortex cells. 
7 methods are defined :
    - image_parameters_extraction() 
    - cortex_unfolding()
    - img_2d_segmentation() 
    - crop_selection()
    - img_2d_polygonal_meshing() 
    - _mesh_from_gmsh()
    - img_2d_triangular_meshing()
"""

## IMPORTS
import numpy as np
import scipy.ndimage as nd
import pandas as pd

import gmsh
from meshio import read as meshread, write as meshwrite

from skimage.morphology import h_minima
from skimage.segmentation import watershed

from timagetk import SpatialImage, LabelledImage

from cellcomplex.property_topomesh.analysis import compute_topomesh_property
from cellcomplex.property_topomesh.creation import triangle_topomesh
from cellcomplex.property_topomesh.extraction import clean_topomesh
from cellcomplex.property_topomesh.topological_operations import topomesh_remove_boundary_vertex
from cellcomplex.property_topomesh.topological_operations import topomesh_remove_boundary_vertex, topomesh_remove_interface_vertex

from timagetk_geometry.grifone import grifone_topomesh

def image_parameters_extraction(row):
    """ Parameters definition for a given file.

    Parameters
    ----------
        row : pandas.Series
            In the image_parameters dataframe that encompass all parameters needed 
            for mesh extraction, the row associated to the current image.
    
    Return
    ------
        In this order : 
        - center, radius, 
        - crop_anchor, crop_width, crop_height, 
        - cellplate_left_end, cellplate_right_end, 
        - crop_anchor2, crop_width2, crop_height2,
        - crop_anchor3, crop_width3, crop_height3,
        - cellplate_left_end2, cellplate_right_end2, 
        - cellplate_left_end3, cellplate_right_end3
    
    """
    crop_anchor2=crop_width2=crop_height2=crop_anchor3=crop_width3=crop_height3 = float('nan')
    cellplate_left_end2=cellplate_right_end2=cellplate_left_end3=cellplate_right_end3 = float('nan')
    # - Cortex extraction parameters
    center, radius = row.Circle_coord.split('],')
    radius = float(radius.replace(')',''))
    center = [float(e.replace('(','')) for e in center.replace('[','').replace(']','').split(',')]
    # - Crop selection coordinates
    crop_anchor, crop = row.crop.split('],')
    crop_anchor = [float(e.replace('(','')) for e in crop_anchor.replace('[','').replace(']','').split(',')]
    crop_width, crop_height = [float(e.replace('(','').replace(')','')) for e in crop.split(',')]
    
    if isinstance(row.crop2, str) :
        crop_anchor2, crop2 = row.crop2.split('],')
        crop_anchor2 = [float(e.replace('(','')) for e in crop_anchor2.replace('[','').replace(']','').split(',')]
        crop_width2, crop_height2 = [float(e.replace('(','').replace(')','')) for e in crop2.split(',')]

        if isinstance(row.crop3, str) :
            crop_anchor3, crop3 = row.crop3.split('],')
            crop_anchor3 = [float(e.replace('(','')) for e in crop_anchor3.replace('[','').replace(']','').split(',')]
            crop_width3, crop_height3 = [float(e.replace('(','').replace(')','')) for e in crop3.split(',')]
        
    # - Cell plate attachment point prediction
    cplate_l1, cplate_l2, cplate_r1, cplate_r2 = row.cplate.replace('(','').replace(')','').split(',')
    cellplate_left_end, cellplate_right_end = (float(cplate_l1), float(cplate_l2)), (float(cplate_r1), float(cplate_r2))
    if isinstance(row.cplate2, str) :
        cplate_l1, cplate_l2, cplate_r1, cplate_r2 = row.cplate2.replace('(','').replace(')','').split(',')
        cellplate_left_end2, cellplate_right_end2 = (float(cplate_l1), float(cplate_l2)), (float(cplate_r1), float(cplate_r2))

        if isinstance(row.cplate3, str) :
            cplate_l1, cplate_l2, cplate_r1, cplate_r2 = row.cplate3.replace('(','').replace(')','').split(',')
            cellplate_left_end3, cellplate_right_end3 = (float(cplate_l1), float(cplate_l2)), (float(cplate_r1), float(cplate_r2))
        
    return (center, radius, crop_anchor, crop_width, crop_height, 
            cellplate_left_end, cellplate_right_end, crop_anchor2, crop_width2, crop_height2,
            crop_anchor3, crop_width3, crop_height3,cellplate_left_end2, cellplate_right_end2,cellplate_left_end3, cellplate_right_end3)
    
def cortex_unfolding(img, img_2d, radius, center, start_angle):
    """ Extraction of a 2D intensity image as a unfold cylinder 
    displaying the cortex cell file according to circle positioning.
    
    Parameters
    ----------
        img : timagetk.SpatialImage
            3D root confocal image
        img_2d : timagetk.SpatialImage
            2D root cross section
        radius : int
            Radius of the cortex selection cylinder.
        center : list
            Position of the center of the cylinder/cortex.
        start_angle : int
            Angle (deg) of virtual cut of the cylinder and
            strating point of the unfolding.
    Return
    ------
        img_2d : timagetk.SpatialImage
            2D intensity image of the selected cortex cells. 
    """
    voxelsize = img_2d.voxelsize 
    section_extent = img_2d.extent 
    n_points = int(np.ceil(2*np.pi*radius/np.mean(voxelsize)))  

    circle_thetas = np.radians(np.linspace(start_angle, start_angle+360, n_points+1))  
    circle_x = center[0] + radius*np.cos(circle_thetas) 
    circle_y = center[1] + radius*np.sin(circle_thetas)  

    circle_in_image = np.ones_like(circle_thetas).astype(bool)
    circle_in_image = circle_in_image & (circle_x >= -voxelsize[1]/2)
    circle_in_image = circle_in_image & (circle_x <= section_extent[1]-voxelsize[1]/2)
    circle_in_image = circle_in_image & (circle_y >= -voxelsize[0]/2)
    circle_in_image = circle_in_image & (circle_y <= section_extent[0]-voxelsize[0]/2)

    circle_x = circle_x[circle_in_image]
    circle_y = circle_y[circle_in_image]

    circle_r = np.arange(len(circle_x)) 
    circle_z = np.arange(img.shape[1])*img.voxelsize[1]
    rr, zz = np.meshgrid(circle_r, circle_z)

    xx = circle_x[rr]
    yy = circle_y[rr]

    coords = np.transpose([yy, zz, xx]) / np.array(img.voxelsize)
    coords = np.round(coords).astype(int)
    coords = np.maximum(0, np.minimum(np.array(img.shape)-1, coords)) 
    coords = tuple(np.transpose(coords))

    # New image from intensity array
    img_slice = img.get_array()[coords]
    img_2d = SpatialImage(img_slice, voxelsize=(np.mean(voxelsize), img.voxelsize[0]), not_a_label=0)
    return img_2d

def img_2d_segmentation(img_2d, sigma, h_min):
    """ Segmentation of a 2D intensity image. Preprocessing step of 
    gaussian filtering and segmentation using a watershed algorithm. 
    
    Parameters
    ----------
        img_2d : timagetk.SpatialImage
            2D image of selected cortex cells
        sigma : float
            Value set for gaussian filtering prior to segmentation
        hmin : float
            Hmin value used for seed detection

    Return
    ------
        seg_img_2d : timagetk.LabelledImage
            2D labelled image of the selected cortex cells. 
    """
    smooth_img_2d = nd.gaussian_filter(img_2d, sigma=sigma/np.array(img_2d.voxelsize))
    seed_img_2d, n_cells = nd.label(h_minima(smooth_img_2d, h=h_min))
    print(f"--> Found {n_cells} seeds")

    seg_gaussian_sigma = 0.75 #postprocessing gaussian filtering
    seg_smooth_img_2d = nd.gaussian_filter(img_2d, sigma=seg_gaussian_sigma/np.array(img_2d.voxelsize))
    seg_img_2d = watershed(seg_smooth_img_2d, seed_img_2d)
    return seg_img_2d

def crop_selection(seg_img_2d,cortex_extent,cortex_crop_anchor,cortex_crop_width,cortex_crop_height):
    """ Selection of a relevant crop in the segmented image, 
    centered arround the lateral walls of a dividing cell.
    
    Parameters
    ----------
        seg_img_2d: timagetk.LabelledImage
            2D labelled image of the selected cortex cells
        cortex_extent : list
            extent of the 2D image of the cortex cells
        cortex_crop_anchor : list
            x,y coordss of the top left corner of the crop
        cortex_crop_width : int
        cortex_crop_height : int

    Return
    ------
        sub_seg_img_2d : timagetk.LabelledImage
            Crop of the 2D labelled image of cortex cells. 
        anchor : list
            x,y positions of the crop in the labelled image
        width : float
        height float
    """
    voxelsize = seg_img_2d.voxelsize
    seg_extent = seg_img_2d.extent
    y_rescalling=seg_extent[0]/cortex_extent[0]
    x_rescalling=seg_extent[1]/cortex_extent[1]
    anchor=[x_rescalling*cortex_crop_anchor[0],y_rescalling*cortex_crop_anchor[1]]
    print(f'anchor: {anchor}')
    width,height=x_rescalling*cortex_crop_width, y_rescalling*cortex_crop_height
    
    crop_window = [(anchor[1], anchor[1]+height), (anchor[0], anchor[0]+width)] 

    if crop_window is not None:
        crop_coords = np.array([[int(np.floor(w/voxelsize[k])) for w in win] 
                                for k,win in enumerate(crop_window)])
        sub_seg_img_2d = LabelledImage(seg_img_2d.get_array()[crop_coords[0,0]:crop_coords[0,1],
                                                            crop_coords[1,0]:crop_coords[1,1],],
                                        voxelsize=voxelsize,
                                        not_a_label=0)
    else:
        sub_seg_img_2d = seg_img_2d
    return sub_seg_img_2d, anchor,width,height

def img_2d_polygonal_meshing(sub_seg_img_2d,seg_img_2d,pad_width=10):
    """ Polygonal mesh extraction.
    
    Parameters
    ----------
        sub_seg_img_2d : timagetk.LabelledImage
            Crop of the 2D labelled image of cortex cells. 
        seg_img_2d: timagetk.LabelledImage
            2D labelled image of the selected cortex cells
        pad_width: int
            Default value is 10. Outer frame position.

    Return
    ------
        element_topomesh : cellcomplex.PropertyTopomesh
            Polygonal mesh on which the cells correspond to 
            the polygonal faces and the 3WJ to the vertices.
    """
    # - Image padding to add an outer frame.
    padded_seg_img_2d = LabelledImage(np.pad(sub_seg_img_2d.get_array(), 
                                            pad_width=pad_width, 
                                            mode='constant', 
                                            constant_values=((1000, 1001),(1002, 1003))),
                                    voxelsize=seg_img_2d.voxelsize)
    # First mesh generation using wisps (topological elements defined by 
    # their neighbors) of dimension 0 (vertices), 1 (edges) or 2 (faces).
    element_topomesh = grifone_topomesh(padded_seg_img_2d, dimension=2, 
                                        pruning=False, polygonal=False, 
                                        background_label=0, fuse_vertices=True)

    #- New scaling of barycenter positions due to the padding.
    rescaling = np.array([seg_img_2d.voxelsize[1]/seg_img_2d.voxelsize[0], 
                        seg_img_2d.voxelsize[0]/seg_img_2d.voxelsize[1], 1]) 
    element_topomesh.update_wisp_property('barycenter', 0, 
                                        {v: p*rescaling - pad_width*np.array(seg_img_2d.voxelsize[::-1]+[0]) 
                                        for v, p in element_topomesh.wisp_property('barycenter', 0).items()})

    # Mesh modifications in order to reconstruct a polygonal mesh on which the cells 
    # correspond to the polygonal faces and the 3WJ to the vertices.
    #- Remove cells that were added in the image borders to create an outer frame. 
    margin_cells = [1000, 1001, 1002, 1003]
    for c in margin_cells:
        if c in element_topomesh.wisps(3):
            element_topomesh.remove_wisp(3, c)

    faces_to_remove = [f for f in element_topomesh.wisps(2) if element_topomesh.nb_regions(2,f)==0]
    for f in faces_to_remove:
        element_topomesh.remove_wisp(2, f)
            
    #- Remove the vertices tha are not presetn on the cell edges
    vertices_to_remove = [v for v in element_topomesh.wisps(0) if element_topomesh.wisp_property('dimension', 0)[v] == 2]
    for v in vertices_to_remove:
        topomesh_remove_interface_vertex(element_topomesh, v)

    # - Remove the vertices that are not at the position of a 3WJ
    vertices_to_remove = [v for v in element_topomesh.wisps(0) if element_topomesh.wisp_property('dimension', 0)[v] == 1]
    for v in vertices_to_remove:
        topomesh_remove_boundary_vertex(element_topomesh, v)

    #- Remove the wisps that go beyond the frame 
    element_topomesh = clean_topomesh(element_topomesh, 2)
    return element_topomesh

def _mesh_from_gmsh():
    """Wisps extraction from a gmsh mesh.
    
    Parameters
    ----------
    None
    
    Returns
    -------
    vertices:array
        Vertex indices.
    vertex_points:array
        Vertex coordinates.
    all_triangle_vertices:array
        Vertex indices per triangle.
    """
    
    vertices, vertex_points, _ = gmsh.model.mesh.getNodes()
    print("vertices =",vertices)
    print("vertex_points=",vertex_points)
    vertices = vertices.astype(int)
    vertex_points = vertex_points.reshape((len(vertices), -1)).astype(float)
    all_triangle_vertices = []
    
    for f in gmsh.model.getEntities(2):
        _, (triangles,), (triangle_vertices,) = gmsh.model.mesh.getElements(*f)
        triangle_vertices = triangle_vertices.reshape((len(triangles), -1)).astype(int)
        all_triangle_vertices += list(triangle_vertices)

    return vertices, vertex_points, all_triangle_vertices

def img_2d_triangular_meshing(element_topomesh, wall_width = 0.2, filename=''):
    """ Triangular mesh extraction.

    Parameters
    ----------
        element_topomesh : cellcomplex.PropertyTopomesh
            Polygonal mesh on which the cells correspond to 
            the polygonal faces and the 3WJ to the vertices.
        wall_width : float
            Constant thickness of the mesh cell walls.
            Defaukt value is set to 0.2.
        filename : str
            Path and name of mesh saving.

    Return
    ------
        topomesh : cellcomplex.PropertyTopomesh
            Triangular mesh on which the cell wall is descretized
            in triangles of homogeneous size.
    """
    compute_topomesh_property(element_topomesh, 'faces', 1)
    compute_topomesh_property(element_topomesh, 'contour', 1)
    contour_edges = np.array(list(element_topomesh.wisps(1)))[element_topomesh.wisp_property('contour',1).values(list(element_topomesh.wisps(1)))==1]

    exterior_face = element_topomesh.add_wisp(2)
    for e in contour_edges:
        element_topomesh.link(2, exterior_face, e)
    
    gmsh.initialize()
    gmsh.clear()

    # - Definition of the wall thickness
    gmsh.option.setNumber("Mesh.Algorithm", 6) # 6: Frontal-Delaunay
    gmsh.option.setNumber("General.Verbosity", 2) # 0: null verbosiy
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", wall_width/3) 
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", wall_width/3) 

    gmsh.model.add('root')

    vertex_matching, edge_matching, face_matching = {}, {}, {}

    compute_topomesh_property(element_topomesh, 'vertices', 2)
    compute_topomesh_property(element_topomesh, 'barycenter', 2)
    compute_topomesh_property(element_topomesh, 'oriented_borders', 2)

    for f in element_topomesh.wisps(2):
        face_vertices = element_topomesh.wisp_property('vertices', 2)[f]
        oriented_edges, orientations = element_topomesh.wisp_property('oriented_borders', 2)[f]

        face_vertex_points = element_topomesh.wisp_property('barycenter', 0).values(face_vertices)
        face_center = element_topomesh.wisp_property('barycenter', 2)[f]

        edge_vertices = element_topomesh.wisp_property('vertices', 1).values(oriented_edges)
        edge_vertex_points = element_topomesh.wisp_property('barycenter', 0).values(edge_vertices)

        #- For each edge a vector is calculated
        edge_vectors = edge_vertex_points[:, 1] - edge_vertex_points[:, 0]
        edge_vectors /= np.linalg.norm(edge_vectors, axis=-1)[:, np.newaxis]
        
        #- Calculates the normal vector orieneted towards the center of the cell.
        edge_normals = edge_vectors[:, np.array([1, 0, 2])] * np.array([-1, 1, 0])
        edge_centers = edge_vertex_points.mean(axis=1)
        edge_center_vectors = face_center - edge_centers
        edge_normal_dot_products = np.einsum("...ij,...ij->...i", edge_normals, edge_center_vectors)
        edge_normals *= np.sign(edge_normal_dot_products)[:, np.newaxis] 
        
        #- The offset of "wall_width" is added normally to the edge axis.
        vertex_vectors = np.zeros_like(face_vertex_points)
        for k in range(3):
            vertex_vectors[:,k] += wall_width*nd.sum(edge_normals[:,k], edge_vertices[:,0], index=face_vertices)
            vertex_vectors[:,k] += wall_width*nd.sum(edge_normals[:,k], edge_vertices[:,1], index=face_vertices)
        
        if f != exterior_face:
            gmsh_vertex_points = face_vertex_points + vertex_vectors/2
        else:
            gmsh_vertex_points = face_vertex_points - vertex_vectors/2
        
        for v, p in zip(face_vertices, gmsh_vertex_points):
            tag = gmsh.model.geo.addPoint(p[0], p[1], p[2])
            vertex_matching[(f,v)] = tag

        for e in oriented_edges:
            v1, v2 = element_topomesh.borders(1, e)
            tag = gmsh.model.geo.addLine(vertex_matching[(f,v1)], vertex_matching[(f,v2)])
            edge_matching[(f,e)] = tag
        tag = gmsh.model.geo.addCurveLoop([o*edge_matching[(f,e)] for e,o in zip(oriented_edges, orientations)])
        face_matching[f] = tag
    cell_faces = [f for f in element_topomesh.wisps(2) if f != exterior_face] 
    
    gmsh.model.geo.addPlaneSurface([face_matching[exterior_face]] + [face_matching[f] for f in cell_faces])
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(2)

    #- Extract the wisp information needed to unambiguously switch between gmsh and cellcomplex mesh definition.
    vertices, vertex_points, all_triangle_vertices = _mesh_from_gmsh()

    gmsh.write(f"{filename}.stl")
    gmsh.finalize()
    
    #- Mesh rescaling and rotation
    mesh = meshread(f"{filename}.stl") 
    theta = np.pi/2
    rescaling_factor = 3/10
    rotation_matrix = np.array([[np.cos(theta), np.sin(theta), 0],
                                [-np.sin(theta), np.cos(theta), 0],
                                [0, 0, 1]])
    mesh.points = np.dot(mesh.points*rescaling_factor, rotation_matrix)

    meshwrite(f"{filename}.obj", mesh)
    meshwrite(f"{filename}.ply", mesh, binary=False)

    vertex_positions = dict(zip(vertices, vertex_points))

    #- Mesh generation using cellcomplex for easy visualisation 
    topomesh = triangle_topomesh(all_triangle_vertices, vertex_positions)

    return topomesh
