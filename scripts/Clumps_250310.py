get_ipython().magic('reset -sf') #command to initialize iPython environment
get_ipython().magic('clear') #iPython screen clear

import itasca as it
import os
import math
import random

it.command("python-reset-state false")
it.command("""
model new
model large-strain on
model domain extent -10 10 -10 10 -10 10
""")

 
 ####   Define Input variables                      ####
script_directory = r"D:\Dropbox\Office_PC\DEM\Clumps_Reduced"
file_name = "msr20.data"
path_to_file = os.path.join(script_directory, file_name)

radius = 1         # Radius of the sphere
num_latitude = 5   # Number of latitude bands
num_longitude = 5  # Number of longitude slices
randomness_factor = 0.6  # Factor by which to vary the radius randomly

# ===========================================================================================
# Adjustable Input Variables for Monte Carlo Integration and Clump Density
# ===========================================================================================
N_SAMPLES_VOLUME = 100000   # Number of samples for volume & center-of-mass calculation
N_SAMPLES_INERTIA = 100000  # Number of samples for inertia tensor calculation
clump_density = 2700.0     # (kg/m^3), or whatever units you are using
# ===========================================================================================

bpDistance = 180 # 0 ~ 180 The greater, the smoother the pebble distribution
bpRatio = 0.1 # Ratio of the smallest to largest pebble kept in the clump template with 0 < fratio < 1.
bpRadFactor = 1.05 # to control pebble intrusion depth 1.05 is default > 1.0
bprefinenum = 500 # Increase for dense pebble (Caution)
#######################################################

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D, art3d

def generate_sphere_mesh_with_randomness(radius, num_latitude, num_longitude, randomness_factor):
    vertices = []
    facets = []

    # Top vertex
    vertices.append((0, 0, radius))

    # Generate vertices
    for i in range(1, num_latitude):
        theta = np.pi * i / num_latitude  # Latitude angle
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)

        for j in range(num_longitude):
            phi = 2 * np.pi * j / num_longitude  # Longitude angle
            rand_radius = radius * (1 + np.random.uniform(-randomness_factor, randomness_factor))
            x = rand_radius * sin_theta * np.cos(phi)
            y = rand_radius * sin_theta * np.sin(phi)
            z = radius * cos_theta  # z remains the same to maintain the overall shape
            vertices.append((x, y, z))

    # Bottom vertex
    vertices.append((0, 0, -radius))

    # Generate triangular facets for the top cap
    for j in range(num_longitude):
        p1 = 0
        p2 = j + 1
        p3 = (j + 1) % num_longitude + 1
        
        
        facets.append((p1, p2, p3))

    # Generate triangular facets for the middle
    for i in range(1, num_latitude - 1):
        for j in range(num_longitude):
            p1 = (i - 1) * num_longitude + j + 1
            p2 = p1 + num_longitude
            p3 = p2 + 1 if (j + 1) < num_longitude else p2 + 1 - num_longitude
            p4 = p1 + 1 if (j + 1) < num_longitude else p1 + 1 - num_longitude
            facets.append((p1, p2, p3))
            facets.append((p1, p3, p4))

    # Generate triangular facets for the bottom cap
    bottom_vertex_index = len(vertices) - 1
    for j in range(num_longitude):
        p1 = bottom_vertex_index
        p2 = bottom_vertex_index - (j + 1)
        p3 = bottom_vertex_index - ((j + 1) % num_longitude + 1)
        facets.append((p1, p2, p3))

    return vertices, facets

def compute_normal(v0, v1, v2):
    edge1 = np.subtract(v1, v0)
    edge2 = np.subtract(v2, v0)
    normal = np.cross(edge1, edge2)
    normal = normal / np.linalg.norm(normal)  # Normalize the vector
    return normal

def ensure_outward_normals(vertices, facets):
    sphere_center = np.array([0, 0, 0])
    corrected_facets = []
    for facet in facets:
        v0 = np.array(vertices[facet[0]])
        v1 = np.array(vertices[facet[1]])
        v2 = np.array(vertices[facet[2]])
        normal = compute_normal(v0, v1, v2)
        center = np.mean([v0, v1, v2], axis=0)
        dot_product = np.dot(normal, center - sphere_center)
        if dot_product < 0:  # Normal is pointing inward
            corrected_facets.append((facet[0], facet[2], facet[1]))
        else:
            corrected_facets.append(facet)
    return corrected_facets

def verify_normals(vertices, facets):
    normals = []
    for facet in facets:
        v0 = vertices[facet[0]]
        v1 = vertices[facet[1]]
        v2 = vertices[facet[2]]
        normal = compute_normal(np.array(v0), np.array(v1), np.array(v2))
        normals.append(normal)
        center = np.mean([v0, v1, v2], axis=0)
        dot_product = np.dot(normal, center)
        print(f"Facet {facet} normal: {normal}, dot product with center: {dot_product}")

    return normals

def plot_sphere_mesh_with_normals(vertices, facets, normals):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot vertices
    x = [v[0] for v in vertices]
    y = [v[1] for v in vertices]
    z = [v[2] for v in vertices]
    ax.scatter(x, y, z, c='r', marker='o')

    for i, (xi, yi, zi) in enumerate(vertices):
        ax.text(xi, yi, zi, f'V{i}', color='blue')

    # Plot normals
    for i, normal in enumerate(normals):
        facet = facets[i]
        v0 = vertices[facet[0]]
        v1 = vertices[facet[1]]
        v2 = vertices[facet[2]]
        center = np.mean([v0, v1, v2], axis=0)
        ax.quiver(center[0], center[1], center[2], normal[0], normal[1], normal[2], length=1.0, color='blue')

    # Plot facets
    for facet in facets:
        v0 = vertices[facet[0]]
        v1 = vertices[facet[1]]
        v2 = vertices[facet[2]]
        poly3d = [[v0, v1, v2]]
        ax.add_collection3d(art3d.Poly3DCollection(poly3d, facecolors='cyan', linewidths=1, edgecolors='r', alpha=.25))
    
    plt.show()

def print_facet_vertices(vertices, facets):
    for i, facet in enumerate(facets):
        v0 = vertices[facet[0]]
        v1 = vertices[facet[1]]
        v2 = vertices[facet[2]]
        print(f"Facet {i}:")
        print(f"  Vertex 0: {v0}")
        print(f"  Vertex 1: {v1}")
        print(f"  Vertex 2: {v2}")

####
#### Monte Carlo Integration,
####

def get_clump_bounding_box(pebble_list):
    """
    Determine the axis-aligned bounding box of the union of spheres.
    Returns (xmin, xmax, ymin, ymax, zmin, zmax).
    """

    # Initialize mins and maxes
    xmin = ymin = zmin = float('inf')
    xmax = ymax = zmax = float('-inf')
    
    for pebble in pebble_list:
        cx = pebble.pos_x()
        cy = pebble.pos_y()
        cz = pebble.pos_z()
        r  = pebble.radius()
        
        xmin = min(xmin, cx - r)
        xmax = max(xmax, cx + r)
        ymin = min(ymin, cy - r)
        ymax = max(ymax, cy + r)
        zmin = min(zmin, cz - r)
        zmax = max(zmax, cz + r)

    return (xmin, xmax, ymin, ymax, zmin, zmax)

def is_point_in_clump(x, y, z, pebble_list):
    """
    Check if point (x, y, z) is inside the union of spheres (the clump).
    Returns True if inside or on any sphere.
    """
    for pebble in pebble_list:
        cx = pebble.pos_x()
        cy = pebble.pos_y()
        cz = pebble.pos_z()
        r  = pebble.radius()
        
        dx = x - cx
        dy = y - cy
        dz = z - cz
        dist_sq = dx*dx + dy*dy + dz*dz
        if dist_sq <= r*r:
            return True
    return False

def compute_clump_volume_center(pebble_list, N_SAMPLES, density):
    """
    1) Estimate the volume of the union of spheres (clump) via Monte Carlo.
    2) Estimate the center of mass coordinates assuming uniform density.
    
    Returns (volume_est, cm_x, cm_y, cm_z).
    """

#    for pebble_obj in pebble_list:
#        print(f"{pebble_obj.id()} {pebble_obj.pos_x()} {pebble_obj.pos_y()} {pebble_obj.pos_z()}\n")

    (xmin, xmax, ymin, ymax, zmin, zmax) = get_clump_bounding_box(pebble_list)
    box_vol = (xmax - xmin) * (ymax - ymin) * (zmax - zmin)
    
    inside_count = 0
    sum_x = 0.0
    sum_y = 0.0
    sum_z = 0.0
    
    for _ in range(N_SAMPLES):
        x = random.uniform(xmin, xmax)
        y = random.uniform(ymin, ymax)
        z = random.uniform(zmin, zmax)
        
        if is_point_in_clump(x, y, z, pebble_list):
            inside_count += 1
            sum_x += x
            sum_y += y
            sum_z += z
    
    fraction_inside = inside_count / N_SAMPLES
    volume_est = fraction_inside * box_vol

    if inside_count > 0:
        cm_x = sum_x / inside_count
        cm_y = sum_y / inside_count
        cm_z = sum_z / inside_count
    else:
        # Degenerate case if no points are inside
        cm_x = cm_y = cm_z = 0.0

    return volume_est, cm_x, cm_y, cm_z

def compute_clump_inertia(pebble_list, cx, cy, cz, volume_est, N_SAMPLES, density):
    """
    Estimate the moment of inertia tensor about the clump's center of mass (cx, cy, cz)
    via Monte Carlo sampling.
    
    Returns (I_xx, I_yy, I_zz, I_xy, I_xz, I_yz).
    """
    (xmin, xmax, ymin, ymax, zmin, zmax) = get_clump_bounding_box(pebble_list)
    box_vol = (xmax - xmin) * (ymax - ymin) * (zmax - zmin)
    
    inside_count = 0
    I_xx = 0.0
    I_yy = 0.0
    I_zz = 0.0
    I_xy = 0.0
    I_xz = 0.0
    I_yz = 0.0
    
    for _ in range(N_SAMPLES):
        x = random.uniform(xmin, xmax)
        y = random.uniform(ymin, ymax)
        z = random.uniform(zmin, zmax)
        
        if is_point_in_clump(x, y, z, pebble_list):
            inside_count += 1
            rx = x - cx
            ry = y - cy
            rz = z - cz

            I_xx += (ry * ry + rz * rz)
            I_yy += (rx * rx + rz * rz)
            I_zz += (rx * rx + ry * ry)
            I_xy -= (rx * ry)
            I_xz -= (rx * rz)
            I_yz -= (ry * rz)

    if inside_count == 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    
    fraction_inside = inside_count / N_SAMPLES
    mass_est = density * volume_est  # total mass
    
    I_xx = I_xx / inside_count * mass_est
    I_yy = I_yy / inside_count * mass_est
    I_zz = I_zz / inside_count * mass_est
    I_xy = I_xy / inside_count * mass_est
    I_xz = I_xz / inside_count * mass_est
    I_yz = I_yz / inside_count * mass_est
    
    return (I_xx, I_yy, I_zz, I_xy, I_xz, I_yz)


# Generate the mesh
vertices, facets = generate_sphere_mesh_with_randomness(radius, num_latitude, num_longitude, randomness_factor)

# Ensure normals point outward
corrected_facets = ensure_outward_normals(vertices, facets)

# Verify the normals
normals = verify_normals(vertices, corrected_facets)

# Print the vertices of each facet
print_facet_vertices(vertices, corrected_facets)

# Plot the vertices, facets, and normals
#plot_sphere_mesh_with_normals(vertices, corrected_facets, normals)

for i, facet in enumerate(facets):
    v0 = vertices[facet[0]]
    v1 = vertices[facet[1]]
    v2 = vertices[facet[2]]
    
    it.command(f"""
        geometry polygon create by-positions {v0} {v1} {v2} set 'whiba'
    """)

it.command(f"""
    clump template create name 'akas' ...
            geometry 'whiba' ...
            bubblepack ratio {bpRatio} distance {bpDistance} radfactor {bpRadFactor} refinenum {bprefinenum} ...
            calculate-surface
            
    clump generate density {clump_density} number 1 template 1 'akas'
""")

#clump_obj = it.clump.find(1)
pebble_list = list(it.clump.pebble.list())

# ==========================================================================
# Monte Carlo Computations (Using the Input Variables Above)
# ==========================================================================
volume_est, cmx, cmy, cmz = compute_clump_volume_center(
    pebble_list, 
    N_SAMPLES=N_SAMPLES_VOLUME, 
    density=clump_density
)

I_xx, I_yy, I_zz, I_xy, I_xz, I_yz = compute_clump_inertia(
    pebble_list,
    cx=cmx, cy=cmy, cz=cmz,
    volume_est=volume_est,
    N_SAMPLES=N_SAMPLES_INERTIA,
    density=clump_density
)

mass_est = clump_density * volume_est  # Monte Carlo mass

# ==========================================================================
# Write Results to File, Overwriting Default DEM Mass/Inertia
# ==========================================================================
with open(path_to_file, 'w') as f:
    f.write("# Monte Carlo Molecule for Clumps\n")
    f.write("# header section:\n")
    f.write(f"{it.clump.pebble.count()} atoms\n")

    # Overwrite the mass with the Monte Carlo estimate
    f.write(f"{mass_est} mass\n")

    # Overwrite the center of mass with the Monte Carlo estimate
    f.write(f"{cmx} {cmy} {cmz} com\n")

    # Overwrite the moment of inertia tensor
    f.write(f"{I_xx} {I_yy} {I_zz} {I_xy} {I_xz} {I_yz} inertia\n\n")

    f.write("# body section:\n")
    f.write("Coords\n\n")

    # Write pebble positions
    for pebble_obj in pebble_list:
        f.write(f"{pebble_obj.id()} {pebble_obj.pos_x()} {pebble_obj.pos_y()} {pebble_obj.pos_z()}\n")

    f.write("\nDiameters\n\n")
    # Write pebble diameters
    for pebble_obj in pebble_list:
        diameter = 2.0 * pebble_obj.radius()
        f.write(f"{pebble_obj.id()} {diameter}\n")

    f.write("\nTypes\n\n")
    for pebble_obj in pebble_list:
        f.write(f"{pebble_obj.id()} 1\n")

    f.write("\nMasses\n\n")
    # Optional: Individual pebble masses (ignores overlaps)
    for pebble_obj in pebble_list:
        vol_sphere = 4.0/3.0 * math.pi * (pebble_obj.radius())**3
        pebble_mass = clump_density * vol_sphere
        f.write(f"{pebble_obj.id()} {pebble_mass}\n")

#    f.write(f"{volume_est} volume\n")