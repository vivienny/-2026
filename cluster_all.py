import open3d as o3d
import numpy as np
import os
import glob
np.random.seed(42)

folder_names = ["design_1", "design_10", "design_12", "design_13", "design_15","design_100","design_101","design_119", "design_125", "design_128"]
EPS = 23.0  # радиус поиска
MIN_CLUSTER_SIZE = 5  # минимальный размер кластера для "крупной части"
NUM_POINTS = 10000  # количество точек в облаке
# ==================================================

def clear_old_files(folder):
    """Удаляет старые PLY файлы в папке перед обработкой"""
    patterns = ["model.ply", "clustered.ply", "clustered_filtered.ply"]
    for pattern in patterns:
        file_path = os.path.join(folder, pattern)
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"🗑Удалён старый файл: {file_path}")

print(" (connected components + фильтрация)...\n")

results = []

for folder in folder_names:
    print(f"{'=' * 40}")
    print(f"Обрабатываю папку: {folder}")
    print(f"{'=' * 40}")

    stl_path = os.path.join(folder, "cadfile.stl")
    ply_path = os.path.join(folder, "model.ply")
    clustered_path = os.path.join(folder, "clustered.ply")
    filtered_path = os.path.join(folder, "clustered_filtered.ply")

    if not os.path.exists(stl_path):
        print(f"Файл {stl_path} не найден\n")
        continue

    # --- Очистка старых файлов перед обработкой ---
    clear_old_files(folder)

    # --- 1. Конвертация STL -> PLY ---
    print(" Конвертация STL в PLY...")
    mesh = o3d.io.read_triangle_mesh(stl_path)
    pcd = mesh.sample_points_poisson_disk(number_of_points=NUM_POINTS)
    o3d.io.write_point_cloud(ply_path, pcd)
    print(f"Сохранение: {ply_path}")

    # --- 2. Кластеризация (connected components) ---
    print("Запускаю кластеризации...")
    labels = np.array(pcd.cluster_dbscan(eps=EPS, min_points=1, print_progress=True))
    max_label = labels.max()
    total_clusters = max_label + 1
    print(f"Найдено всего кластеров: {total_clusters}")

    # --- 3. Сохраняем ВСЕ кластеры (радужное облако) ---
    colors_all = np.random.randint(255, size=(total_clusters, 3)) / 255.
    colors_all = colors_all[labels]
    colors_all[labels < 0] = 0
    pcd.colors = o3d.utility.Vector3dVector(colors_all[:, :3])
    o3d.io.write_point_cloud(clustered_path, pcd)
    print(f"Сохранено: {clustered_path}")

    # --- 4. ФИЛЬТРАЦИЯ: только крупные кластеры ---
    unique, counts = np.unique(labels, return_counts=True)
    large_clusters = [c for c, size in zip(unique, counts) if size >= MIN_CLUSTER_SIZE]

    if large_clusters:
        mask = np.isin(labels, large_clusters)
        filtered_pcd = pcd.select_by_index(np.where(mask)[0])

        filtered_labels = np.array(filtered_pcd.cluster_dbscan(eps=EPS, min_points=1, print_progress=True))
        filtered_max = filtered_labels.max()
        large_parts_count = filtered_max + 1

        colors_large = np.random.randint(255, size=(large_parts_count, 3)) / 255.
        colors_large = colors_large[filtered_labels]
        colors_large[filtered_labels < 0] = 0
        filtered_pcd.colors = o3d.utility.Vector3dVector(colors_large[:, :3])
        o3d.io.write_point_cloud(filtered_path, filtered_pcd)
        print(f"Крупных частей (после фильтрации): {large_parts_count}")
        print(f"Сохранено: {filtered_path}")
    else:
        large_parts_count = 0
        print(f"Крупных кластеров не найдено (уменьши MIN_CLUSTER_SIZE)")

    results.append({
        "Модель": folder,
        "Всего кластеров": total_clusters,
        "Крупных частей": large_parts_count
    })
    print()



