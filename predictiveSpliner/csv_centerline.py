import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.morphology import skeletonize
import os

# Define the filename for the map
map_filename = 'example_map.png'
# Define the output filename for the CSV
csv_filename = 'centerline_points_ros.csv'

# --- Safety Check: Ensure the map file exists ---
if not os.path.exists(map_filename):
    print(f"Error: The file '{map_filename}' was not found.")
    print("Please make sure the map image is in the same directory as the script.")
else:
    # --- Part 1: Load the image and find its centerline ---
    
    # Load the image in grayscale mode
    track_image = imread(map_filename, as_gray=True)
    # Get image dimensions
    height, width = track_image.shape

    # Convert the image to a boolean format (True/False)
    binary_track = track_image > 0

    # Perform the skeletonization algorithm to find the centerline
    skeleton = skeletonize(binary_track)

    # Find the (row, col) coordinates of the centerline pixels (image convention)
    rows, cols = np.where(skeleton)
    
    # --- Part 2: Convert coordinates to ROS convention ---
    
    # ROS convention: (0,0) is at the bottom-left
    # x_ros = cols
    # y_ros = height - 1 - rows
    x_ros = cols
    y_ros = height - 1 - rows
    
    # Combine the x and y coordinates into a single array
    ros_points = np.vstack((x_ros, y_ros)).T
    
    # --- Part 3: Save the points to a CSV file ---
    
    # Save the array to a CSV file with a header
    print(f"Saving ROS coordinates to '{csv_filename}'...")
    np.savetxt(csv_filename, ros_points, delimiter=',', header='x,y', fmt='%d', comments='')
    print(f"Successfully saved {len(ros_points)} points.")

    # --- Part 4: Plot the original map and the centerline ---
    
    print("Processing the image and generating the plot...")

    # Create a plot figure and axis
    fig, ax = plt.subplots(figsize=(10, 6))

    # Display the original track image as the background
    ax.imshow(track_image, cmap='gray')

    # Plot the centerline coordinates on top in red
    # Note: We still use 'cols' and 'rows' for plotting as imshow() uses image convention
    ax.scatter(cols, rows, s=1, c='red', label='Centerline')

    # Set plot titles and labels
    ax.set_title('Centerline of Race Track')
    ax.set_xlabel('X-coordinate (pixels)')
    ax.set_ylabel('Y-coordinate (pixels)')
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    plt.grid(False)

    # Save the final plot to a file
    plot_filename = 'racetrack_centerline_plot.png'
    plt.savefig(plot_filename)
    
    print(f"Successfully created the plot: '{plot_filename}'")