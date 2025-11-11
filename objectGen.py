import cv2
import numpy as np
from tkinter import *
from tkinter import ttk
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

class UniversalShapeDrawer:
    def __init__(self):
        self.root = Tk()
        self.root.title("Universal Shape Drawer → 2D/3D Converter")
        
        # Canvas setup
        self.canvas = Canvas(self.root, width=700, height=500, bg='white', cursor='cross')
        self.canvas.pack(pady=10)
        
        # Drawing variables
        self.drawing = False
        self.points = []
        
        # Shape detection info
        self.detected_shape = ""
        self.info_label = Label(self.root, text="Draw any shape!", font=("Arial", 12))
        self.info_label.pack()
        
        # 3D Shape selector frame
        shape_3d_frame = Frame(self.root, bg='#f0f0f0', relief=RIDGE, bd=2)
        shape_3d_frame.pack(pady=5, padx=10, fill=X)
        
        Label(shape_3d_frame, text="Select 3D Shape:", font=("Arial", 10, "bold"), bg='#f0f0f0').pack(side=LEFT, padx=10)
        
        self.shape_3d_var = StringVar(value="Auto (Extrude)")
        shapes_3d = ["Auto (Extrude)", "Cube", "Sphere", "Cone", "Pyramid", "Cylinder", "Torus", "Prism"]
        
        for shape in shapes_3d:
            Radiobutton(shape_3d_frame, text=shape, variable=self.shape_3d_var, 
                       value=shape, font=("Arial", 9), bg='#f0f0f0').pack(side=LEFT, padx=5)
        
        # Buttons
        btn_frame = Frame(self.root)
        btn_frame.pack(pady=10)
        
        Button(btn_frame, text="🔍 Detect Shape", command=self.detect_and_display, 
               bg='#4CAF50', fg='black', font=("Arial", 10, "bold")).pack(side=LEFT, padx=5)
        Button(btn_frame, text="📐 Convert to 2D", command=self.convert_to_2d,
               bg='#2196F3', fg='black', font=("Arial", 10, "bold")).pack(side=LEFT, padx=5)
        Button(btn_frame, text="🎲 Convert to 3D", command=self.convert_to_3d,
               bg='#FF9800', fg='black', font=("Arial", 10, "bold")).pack(side=LEFT, padx=5)
        Button(btn_frame, text="🗑️ Clear", command=self.clear_canvas,
               bg='#f44336', fg='black', font=("Arial", 10, "bold")).pack(side=LEFT, padx=5)
        
        Label(self.root, text="💡 Draw any 2D shape, then choose what 3D object to create!", 
              font=("Arial", 9), fg='gray').pack()
        
        # Bind mouse events
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)
        
    def start_drawing(self, event):
        self.drawing = True
        self.points = [(event.x, event.y)]
        
    def draw(self, event):
        if self.drawing:
            x, y = event.x, event.y
            if self.points:
                self.canvas.create_line(self.points[-1][0], self.points[-1][1], 
                                       x, y, width=3, fill='black', smooth=True)
            self.points.append((x, y))
            
    def stop_drawing(self, event):
        self.drawing = False
        if len(self.points) > 10:
            self.detect_and_display()
        
    def clear_canvas(self):
        self.canvas.delete("all")
        self.points = []
        self.info_label.config(text="Draw any shape!")
        
    def detect_shape_type(self, approx, contour):
        """Detect what type of shape was drawn"""
        vertices = len(approx)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Check circularity FIRST (more important than vertex count for circles)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        if circularity > 0.7:  # More forgiving circle detection
            return "Circle", approx
        
        if vertices == 3:
            return "Triangle", approx
        elif vertices == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = float(w) / h
            if 0.95 <= aspect_ratio <= 1.05:
                return "Square", approx
            else:
                return "Rectangle", approx
        elif vertices == 5:
            return "Pentagon", approx
        elif vertices == 6:
            return "Hexagon", approx
        elif vertices > 6 and vertices < 15:
            # Check if it's a star
            if self.is_star_shape(approx):
                return "Star", approx
            # Check circularity again for imperfect circles
            elif circularity > 0.6:
                return "Circle", approx
            else:
                return f"Polygon ({vertices} sides)", approx
        else:
            # Complex shape
            if self.is_house_shape(approx):
                return "House", approx
            elif circularity > 0.5:  # Very forgiving for hand-drawn circles
                return "Circle", approx
            return "Complex Shape", approx
    
    def is_star_shape(self, approx):
        """Check if the shape resembles a star"""
        if len(approx) < 8:
            return False
        centroid = approx.mean(axis=0)[0]
        distances = [np.linalg.norm(pt[0] - centroid) for pt in approx]
        if len(distances) > 5:
            variance = np.var(distances)
            return variance > np.mean(distances) * 0.3
        return False
    
    def is_house_shape(self, approx):
        """Check if shape resembles a house"""
        if len(approx) == 5:
            return True
        return False
        
    def detect_and_display(self):
        """Detect the drawn shape and display info"""
        if len(self.points) < 10:
            self.info_label.config(text="Draw a larger shape!")
            return
            
        points = np.array(self.points, dtype=np.int32)
        epsilon = 0.02 * cv2.arcLength(points, True)
        approx = cv2.approxPolyDP(points, epsilon, True)
        
        shape_name, shape_points = self.detect_shape_type(approx, points)
        self.detected_shape = shape_name
        
        self.info_label.config(text=f"✅ Detected: {shape_name} with {len(approx)} vertices")
        
    def convert_to_2d(self):
        """Convert any drawn shape to clean 2D"""
        if len(self.points) < 10:
            self.info_label.config(text="Draw a shape first!")
            return
            
        points = np.array(self.points, dtype=np.int32)
        epsilon = 0.02 * cv2.arcLength(points, True)
        approx = cv2.approxPolyDP(points, epsilon, True)
        
        shape_name, shape_points = self.detect_shape_type(approx, points)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Original drawing
        ax1.set_title("Your Drawing", fontsize=14, fontweight='bold')
        ax1.set_xlim(0, 700)
        ax1.set_ylim(500, 0)
        points_array = np.array(self.points)
        ax1.plot(points_array[:, 0], points_array[:, 1], 'b-', linewidth=2)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)
        
        # Cleaned 2D shape
        ax2.set_title(f"2D {shape_name} (Converted)", fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 700)
        ax2.set_ylim(500, 0)
        
        # Draw the cleaned shape
        if shape_name == "Circle":
            center = shape_points.mean(axis=0)[0]
            radius = np.mean([np.linalg.norm(pt[0] - center) for pt in shape_points])
            circle = plt.Circle(center, radius, color='lightblue', alpha=0.6, edgecolor='blue', linewidth=3)
            ax2.add_patch(circle)
            ax2.plot(center[0], center[1], 'ro', markersize=10)
        else:
            shape_closed = np.vstack([shape_points.reshape(-1, 2), shape_points[0].reshape(1, 2)])
            ax2.fill(shape_closed[:, 0], shape_closed[:, 1], 
                    color='lightblue', alpha=0.6, edgecolor='blue', linewidth=3)
            ax2.plot(shape_points[:, 0, 0], shape_points[:, 0, 1], 'ro', markersize=8)
        
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def convert_to_3d(self):
        """Convert drawn shape to selected 3D object"""
        if len(self.points) < 10:
            self.info_label.config(text="Draw a shape first!")
            return
        
        selected_3d = self.shape_3d_var.get()
        
        fig = plt.figure(figsize=(15, 6))
        
        # Original drawing
        ax1 = fig.add_subplot(121)
        ax1.set_title("Your Drawing", fontsize=14, fontweight='bold')
        ax1.set_xlim(0, 700)
        ax1.set_ylim(500, 0)
        points_array = np.array(self.points)
        ax1.plot(points_array[:, 0], points_array[:, 1], 'b-', linewidth=2)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)
        
        # 3D shape
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.set_title(f"3D {selected_3d}", fontsize=14, fontweight='bold')
        
        # Create selected 3D shape
        if selected_3d == "Cube":
            self.create_cube(ax2)
        elif selected_3d == "Sphere":
            self.create_sphere(ax2)
        elif selected_3d == "Cone":
            self.create_cone(ax2)
        elif selected_3d == "Pyramid":
            self.create_pyramid(ax2)
        elif selected_3d == "Cylinder":
            self.create_cylinder_simple(ax2)
        elif selected_3d == "Torus":
            self.create_torus(ax2)
        elif selected_3d == "Prism":
            points = np.array(self.points, dtype=np.int32)
            epsilon = 0.02 * cv2.arcLength(points, True)
            approx = cv2.approxPolyDP(points, epsilon, True)
            self.create_extruded_shape(ax2, approx)
        else:  # Auto (Extrude)
            points = np.array(self.points, dtype=np.int32)
            epsilon = 0.02 * cv2.arcLength(points, True)
            approx = cv2.approxPolyDP(points, epsilon, True)
            shape_name, shape_points = self.detect_shape_type(approx, points)
            
            if shape_name == "Circle":
                self.create_cylinder_simple(ax2)
            else:
                self.create_extruded_shape(ax2, shape_points)
        
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        plt.tight_layout()
        plt.show()
    
    def create_cube(self, ax):
        """Create a perfect cube"""
        size = 2
        vertices = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],  # Bottom
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]       # Top
        ])
        
        faces = [
            [vertices[0], vertices[1], vertices[2], vertices[3]],  # Bottom
            [vertices[4], vertices[5], vertices[6], vertices[7]],  # Top
            [vertices[0], vertices[1], vertices[5], vertices[4]],  # Front
            [vertices[2], vertices[3], vertices[7], vertices[6]],  # Back
            [vertices[0], vertices[3], vertices[7], vertices[4]],  # Left
            [vertices[1], vertices[2], vertices[6], vertices[5]]   # Right
        ]
        
        face_collection = Poly3DCollection(faces, alpha=0.6, facecolor='cyan', edgecolor='blue', linewidths=2)
        ax.add_collection3d(face_collection)
        
        ax.scatter(*vertices.T, c='red', s=50)
        
    def create_sphere(self, ax):
        """Create a sphere"""
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 20)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones(np.size(u)), np.cos(v))
        
        ax.plot_surface(x, y, z, alpha=0.7, color='cyan', edgecolor='blue', linewidth=0.5)
        
    def create_cone(self, ax):
        """Create a cone"""
        height = 2
        radius = 1
        
        # Base circle
        theta = np.linspace(0, 2*np.pi, 30)
        x_base = radius * np.cos(theta)
        y_base = radius * np.sin(theta)
        z_base = np.zeros_like(theta)
        
        # Apex
        x_apex = 0
        y_apex = 0
        z_apex = height
        
        # Draw base
        ax.plot(x_base, y_base, z_base, 'b-', linewidth=2)
        base_verts = [list(zip(x_base, y_base, z_base))]
        base_poly = Poly3DCollection(base_verts, alpha=0.6, facecolor='cyan', edgecolor='blue')
        ax.add_collection3d(base_poly)
        
        # Draw sides
        for i in range(len(theta)-1):
            side_verts = [[
                [x_base[i], y_base[i], z_base[i]],
                [x_base[i+1], y_base[i+1], z_base[i+1]],
                [x_apex, y_apex, z_apex]
            ]]
            side_poly = Poly3DCollection(side_verts, alpha=0.5, facecolor='lightblue', edgecolor='blue')
            ax.add_collection3d(side_poly)
        
        ax.scatter([x_apex], [y_apex], [z_apex], c='red', s=100)
        
    def create_pyramid(self, ax):
        """Create a square pyramid"""
        base = 1.5
        height = 2
        
        vertices = np.array([
            [-base, -base, 0], [base, -base, 0], [base, base, 0], [-base, base, 0],  # Base
            [0, 0, height]  # Apex
        ])
        
        faces = [
            [vertices[0], vertices[1], vertices[2], vertices[3]],  # Base
            [vertices[0], vertices[1], vertices[4]],  # Side 1
            [vertices[1], vertices[2], vertices[4]],  # Side 2
            [vertices[2], vertices[3], vertices[4]],  # Side 3
            [vertices[3], vertices[0], vertices[4]]   # Side 4
        ]
        
        face_collection = Poly3DCollection(faces, alpha=0.6, facecolor='cyan', edgecolor='blue', linewidths=2)
        ax.add_collection3d(face_collection)
        ax.scatter(*vertices.T, c='red', s=50)
        
    def create_cylinder_simple(self, ax):
        """Create a simple cylinder"""
        height = 2
        radius = 1
        
        theta = np.linspace(0, 2*np.pi, 30)
        z = np.array([0, height])
        theta_grid, z_grid = np.meshgrid(theta, z)
        
        x_grid = radius * np.cos(theta_grid)
        y_grid = radius * np.sin(theta_grid)
        
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.6, color='cyan')
        
        # Draw circles
        x_circle = radius * np.cos(theta)
        y_circle = radius * np.sin(theta)
        ax.plot(x_circle, y_circle, 0, 'b-', linewidth=2)
        ax.plot(x_circle, y_circle, height, 'b-', linewidth=2)
        
    def create_torus(self, ax):
        """Create a torus (donut shape)"""
        R = 1.5  # Major radius
        r = 0.5  # Minor radius
        
        u = np.linspace(0, 2*np.pi, 30)
        v = np.linspace(0, 2*np.pi, 30)
        u, v = np.meshgrid(u, v)
        
        x = (R + r*np.cos(v)) * np.cos(u)
        y = (R + r*np.cos(v)) * np.sin(u)
        z = r * np.sin(v)
        
        ax.plot_surface(x, y, z, alpha=0.7, color='cyan', edgecolor='blue', linewidth=0.3)
        
    def create_extruded_shape(self, ax, shape_points):
        """Create 3D extruded shape (prism) from 2D polygon"""
        points_2d = shape_points.reshape(-1, 2).astype(float)
        points_2d = (points_2d - 350) / 100
        
        height = 2
        
        bottom_face = np.column_stack([points_2d, np.zeros(len(points_2d))])
        top_face = np.column_stack([points_2d, np.full(len(points_2d), height)])
        
        bottom_poly = Poly3DCollection([bottom_face], alpha=0.6, facecolor='cyan', edgecolor='blue')
        ax.add_collection3d(bottom_poly)
        
        top_poly = Poly3DCollection([top_face], alpha=0.6, facecolor='lightblue', edgecolor='blue')
        ax.add_collection3d(top_poly)
        
        for i in range(len(points_2d)):
            next_i = (i + 1) % len(points_2d)
            side_face = np.array([
                bottom_face[i],
                bottom_face[next_i],
                top_face[next_i],
                top_face[i]
            ])
            side_poly = Poly3DCollection([side_face], alpha=0.5, facecolor='cyan', edgecolor='blue')
            ax.add_collection3d(side_poly)
        
        ax.plot(bottom_face[:, 0], bottom_face[:, 1], bottom_face[:, 2], 'b-', linewidth=2)
        ax.plot(top_face[:, 0], top_face[:, 1], top_face[:, 2], 'b-', linewidth=2)
        
        for i in range(len(points_2d)):
            ax.plot([bottom_face[i, 0], top_face[i, 0]], 
                   [bottom_face[i, 1], top_face[i, 1]], 
                   [0, height], 'b-', linewidth=2)
        
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    print("=" * 60)
    print("🎨 UNIVERSAL SHAPE DRAWER & CONVERTER")
    print("=" * 60)
    print("✨ New Feature: 3D Shape Selector!")
    print("\n📝 How to use:")
    print("  1. Draw ANY 2D shape on the canvas")
    print("  2. Select your desired 3D shape from the options")
    print("  3. Click 'Convert to 3D' to see it!")
    print("\n🎲 Available 3D Shapes:")
    print("  • Cube, Sphere, Cone, Pyramid")
    print("  • Cylinder, Torus, Custom Prism")
    print("  • Auto (Extrude your drawing)")
    print("=" * 60)
    
    app = UniversalShapeDrawer()
    app.run()