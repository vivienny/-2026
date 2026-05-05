import open3d as o3d
import numpy as np

print("Open3D установлен и работает!")

# Создадим тестовое облако из случайных точек, чтобы проверить визуализацию
points = np.random.rand(10000, 3)
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)

# Показываем окно с точками
o3d.visualization.draw_geometries([pcd])