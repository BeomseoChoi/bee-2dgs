from __future__ import annotations

from pathlib import Path
from ..utils.types import NamedDict

import random

import numpy as np

import torch
import torch.nn.functional as F

from .loader import config_loader
from .loader import camera_loader
from .loader import gaussian_loader
from .loader import point_cloud_loader
from .loader import dataset_metadata
from . import metric

from .rasterizer import rasterization

from .debug.viewer import training_viewer
from .debug.logger import training_logger
from .debug.logger import training_log_viewer
from .debug import activity
from .debug import assertion

@torch.no_grad()
def aggregate_visibility_records(record_list, gaussian_tensor_ids, device):
    gaussian_ids = gaussian_tensor_ids
    id_to_index = {int(gaussian_id): index for index, gaussian_id in enumerate(gaussian_ids)}

    n_gaussians = len(gaussian_ids)
    n_cameras = len(record_list)
    observation_count = torch.zeros(n_gaussians, dtype=torch.int32)

    for record in record_list:
        for gaussian_id in record.visible_gaussian_ids:
            observation_count[id_to_index[int(gaussian_id)]] += 1
        
    observable_mask = observation_count > 0
    unobservable_mask = ~observable_mask
    observable_indices = torch.nonzero(observable_mask, as_tuple=False).squeeze(1)
    unobservable_indices = torch.nonzero(unobservable_mask, as_tuple=False).squeeze(1)

    result = NamedDict({})
    result.n_cameras = n_cameras
    result.n_gaussians = n_gaussians
    result.observation_count = observation_count.to(device)
    result.observability = observation_count.float().div(max(n_cameras, 1)).to(device)
    result.observable_mask = observable_mask.to(device)
    result.unobservable_mask = unobservable_mask.to(device)
    result.observable_indices = observable_indices.to(device)
    result.unobservable_indices = unobservable_indices.to(device)
    result.observable_gaussian_ids = [gaussian_tensor_ids[i] for i in result.observable_indices]
    result.unobservable_gaussian_ids = [gaussian_tensor_ids[i] for i in result.unobservable_indices]
    result.n_observable_gaussians = int(observable_indices.numel())
    result.n_unobservable_gaussians = int(unobservable_indices.numel())
    result.observable_fraction = result.n_observable_gaussians / max(n_gaussians, 1)
    result.unobservable_fraction = result.n_unobservable_gaussians / max(n_gaussians, 1)
    
    return result

def cull_gaussians(gaussians, cameras, train_camera_indices, device, config):
    raster_settings = config.base.settings.raster
    output_dir = config_loader.get_output_dir(config)
    visibility_log_file = output_dir / "gaussian_visibility.jsonl"

    gaussian_indices = np.arange(gaussians.n).tolist()
    gaussian_tensor: gaussian_loader.GaussianTensor = gaussian_loader.gaussian_tensors(gaussians)
    train_camera_tensor: camera_loader.CameraTensor = camera_loader.camera_tensors(cameras, train_camera_indices, device, raster_settings.width, raster_settings.height)

    gaussian_visibility_logger = activity.GaussianVisibilityLogger(visibility_log_file)
    record_list = gaussian_visibility_logger.log(gaussian_indices, gaussian_tensor, train_camera_indices, train_camera_tensor, raster_settings, gaussian_tensor.xyz.device)
    visibility = aggregate_visibility_records(record_list, gaussian_indices, gaussian_tensor.xyz.device)

    culled_gaussians, culled_gaussian_tensor_ids = gaussian_loader.cull_gaussian_tensor(
        gaussian_tensor,
        gaussian_indices,
        visibility.observable_indices,
        gaussians.max_sh_degree)

    return culled_gaussians, culled_gaussian_tensor_ids

def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_device(cache_images_on_gpu) -> tuple[torch.Device, torch.Device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The custom rasterizer requires CUDA")
    image_cache_device = device if cache_images_on_gpu else torch.device("cpu")

    return device, image_cache_device

def make_optimizer(g: gaussian_loader.Gaussian2D, config: NamedDict) -> torch.optim.Optimizer:
    optimizer_config = config.base.optimizer._2dgs
    groups = [
        {"params": [g.xyz], "lr": optimizer_config.xyz.lr_init, "name": "xyz", "lr_init": optimizer_config.xyz.lr_init, "lr_final": optimizer_config.xyz.lr_final},
        {"params": [g.quat], "lr": optimizer_config.quat.lr_init, "name": "quat", "lr_init": optimizer_config.quat.lr_init, "lr_final": optimizer_config.quat.lr_final},
        {"params": [g.log_scale], "lr": optimizer_config.log_scale.lr_init, "name": "log_scale", "lr_init": optimizer_config.log_scale.lr_init, "lr_final": optimizer_config.log_scale.lr_final},
        {"params": [g.sh_coeffs], "lr": optimizer_config.sh.lr_init, "name": "sh", "lr_init": optimizer_config.sh.lr_init, "lr_final": optimizer_config.sh.lr_final},
        {"params": [g.opacity_logits], "lr": optimizer_config.opacity.lr_init, "name": "opacity", "lr_init": optimizer_config.opacity.lr_init, "lr_final": optimizer_config.opacity.lr_final},
    ]
    return torch.optim.Adam(groups, eps=1e-15)


def update_learning_rates(optimizer: torch.optim.Optimizer, step: int, max_steps: int) -> None:
    interpolation = min(max(step / max(max_steps - 1, 1), 0.0), 1.0)

    for group in optimizer.param_groups:
        lr_init = float(group["lr_init"])
        lr_final = float(group["lr_final"])

        # exponential interpolation
        group["lr"] = lr_init * (lr_final / lr_init) ** interpolation

def depth_to_world_normal(depth: torch.Tensor, camera_tensor: camera_loader.CameraTensor) -> torch.Tensor:
    R_c2w = camera_tensor.R_c2w
    t_c2w = camera_tensor.t_c2w
    focal_length_x = camera_tensor.focal_length_x
    focal_length_y = camera_tensor.focal_length_y
    principal_x = camera_tensor.principal_x
    principal_y = camera_tensor.principal_y
    
    batch_size, height, width = depth.shape
    device = depth.device
    dtype = depth.dtype

    pixel_y, pixel_x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype) + 0.5,
        torch.arange(width, device=device, dtype=dtype) + 0.5,
        indexing="ij",
    )

    ray_x = (pixel_x.unsqueeze(0) - principal_x[:, None, None]) / focal_length_x[:, None, None]
    ray_y = (pixel_y.unsqueeze(0) - principal_y[:, None, None]) / focal_length_y[:, None, None]
    ray_z = torch.ones((batch_size, height, width), dtype=dtype, device=device)

    ray_camera = torch.stack((ray_x, ray_y, ray_z), dim=-1)
    ray_camera = F.normalize(ray_camera, dim=-1, eps=1e-8)

    ray_world = torch.einsum("bij,bhwj->bhwi", R_c2w, ray_camera)
    point_world = (t_c2w[:, None, None, :] + depth[..., None] * ray_world)

    tangent_x = point_world[:, 1:-1, 2:, :] - point_world[:, 1:-1, :-2, :]
    tangent_y = point_world[:, 2:, 1:-1, :] - point_world[:, :-2, 1:-1, :]

    normal = torch.cross(tangent_x, tangent_y, dim=-1)

    return F.normalize(normal, dim=-1, eps=1e-8)

def update_active_sh_degree(iteration: int, active_sh_degree: int, max_sh_degree: int) -> int:
    if active_sh_degree < max_sh_degree:
        if iteration <= 3000:
            return 0
        elif iteration <= 4500:
            return 1
        elif iteration <= 6000:
            return 2
        else:
            return 3
        
    return active_sh_degree

def update_distortion_weight(iteration: int, start_at: int, lambda_distortion: float) -> float:
    return lambda_distortion if iteration >= start_at else 0.0

def update_normal_weight(iteration: int, start_at: int, lambda_normal: float) -> float:
    return lambda_normal if iteration >= start_at else 0.0

def run(config: NamedDict) -> None:
    setup_seed(config.base.run.seed)

    dataset_dir = config_loader.get_use_dataset_dir(config)
    output_dir = config_loader.get_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    raster_settings: NamedDict = config.base.settings.raster
    cache_images_on_gpu = bool(config.base.train.cache_images_on_gpu)
    device, image_cache_device = setup_device(cache_images_on_gpu)

    point_cloud = point_cloud_loader.get_point_cloud_from_colmap(dataset_dir)
    cameras = camera_loader.get_cameras_from_colmap(dataset_dir)

    metadata_path = config_loader.get_use_dataset_metadata_file(config)
    dataset_split = dataset_metadata.load_dataset_split(
        cameras,
        metadata_path,
        dataset_dir=dataset_dir,
        expected_dataset_path=config_loader.get_use_dataset_dir_name(config),
        expected_dataset_key=str(config.base.dataset.use),
    )
    cameras = list(dataset_split.ordered_cameras)
    train_camera_indices = list(dataset_split.train_indices)
    train_cameras = list(dataset_split.train_cameras)

    background = torch.tensor(config.base.train.background, dtype=torch.float32, device=device).clamp(0.0, 1.0).contiguous()
    train_targets = [
        camera_loader.camera_image(
            camera,
            raster_settings.width,
            raster_settings.height,
            image_cache_device,
            apply_alpha=True,
            background=background.detach().cpu(),
            return_alpha=False
        ) for camera in train_cameras
    ]

    n_train = len(train_cameras)
    if not cache_images_on_gpu:
        train_targets = [target.pin_memory() for target in train_targets]

    n_batch = min(int(config.base.train.camera_batch_size), n_train)

    gaussians = gaussian_loader.Gaussian2D()
    camera_positions = np.asarray([camera.t_vec_c2w for camera in train_cameras], dtype=np.float32)
    gaussians.init_from_point_cloud(
        point_cloud.points,
        point_cloud.colors,
        raster_settings.max_sh_degree,
        camera_positions,
        normal_knn=16,
        device=device
    )

    if config.base.train.init_frustum_culling:
        gaussians, _ = cull_gaussians(gaussians, cameras, train_camera_indices, device, config)

    optimizer = make_optimizer(gaussians, config)
    camera_extent = camera_loader.get_camera_extent(train_cameras)
    scene_extent = float(camera_extent.radius) # about 5.5

    from . import densification
    densify_config = config_loader.get_use_densification_config(config)
    densification_state = densification.DensificationState.create(gaussians.n, device=device)
    densification_report = NamedDict({})

    try:
        log_stats = bool(config.base.train.log_stats)
        show_stats = bool(config.base.train.show_stats)
        show_viewer = bool(config.base.train.show_viewer)

        logger: training_logger.TrainingLogger | None = None
        log_viewer: training_log_viewer.TrainingLogViewer | None = None
        viewer: training_viewer.TrainingViewer | None = None

        if log_stats:
            log_path: Path = output_dir / "training_log.jsonl"
            logger = training_logger.TrainingLogger(
                log_path,
                flush_every=int(config.base.diagnostics.flush_every)
            )
            config.cached.diagnostics_file = str(logger.path)
    
            if show_stats:
                assert log_stats == True
                html_path = Path(__file__).parent / "debug" / "logger" / "training_log_viewer.html"
                log_viewer = training_log_viewer.TrainingLogViewer(
                    log_path=log_path,
                    html_path=html_path, 
                    port=8090
                )

                log_viewer.start()
        
        if show_viewer:
            viewer = training_viewer.TrainingViewer(
                html_path=Path(__file__).parent / "debug" / "viewer" / "training_viewer.html",
                host="0.0.0.0",
                port=8091,
                width=int(raster_settings.width),
                height=int(raster_settings.height),
                initial_eye=config.base.train.initial_eye,
                initial_target = config.base.train.initial_target,
                initial_up = config.base.train.initial_up,
                fov_y_deg = config.base.train.fov_y_deg,
                jpeg_quality=90,
            )
            viewer.start()

        loss_settings: NamedDict = config.base.loss
        iteration_settings = config.base.iteration
        steps: int = int(iteration_settings.steps)

        if viewer is not None:
            viewer.wait_for_training_start()

        for step in range(steps):
            iteration: int = step + 1
            
            def update_densify_config(iteration:int, densify_config: NamedDict):
                if iteration <= 1000:
                    densify_config.densification_interval = 10
            
            update_densify_config(iteration, densify_config)

            raster_settings.active_sh_degree = update_active_sh_degree(iteration, raster_settings.active_sh_degree, raster_settings.max_sh_degree)
            distortion_weight = update_distortion_weight(iteration, int(loss_settings.dist_start_at), float(loss_settings.lambda_dist))
            normal_weight = update_normal_weight(iteration, int(loss_settings.normal_start_at), float(loss_settings.lambda_normal))
            update_learning_rates(optimizer, step, steps)

            optimizer.zero_grad()

            train_batch_indices = random.sample(range(n_train), n_batch)
            gaussian_tensor = gaussian_loader.gaussian_tensors(gaussians)
            camera_tensor: camera_loader.CameraTensor = camera_loader.camera_tensors(train_cameras, train_batch_indices, device, raster_settings.width, raster_settings.height)
            target = torch.stack([train_targets[index] for index in train_batch_indices], dim=0).to(device=device, non_blocking=True)

            ndc_xy_dummy = torch.zeros((n_batch, gaussians.n, 2), dtype=torch.float32, device=device, requires_grad=True)

            rgb, depth, normal, distortion_map, accumulated_alpha, radius = rasterization.rasterize_gaussian2d(gaussian_tensor, camera_tensor, background, ndc_xy_dummy, raster_settings)

            alpha_valid = accumulated_alpha > 1e-6
            depth_normal = depth_to_world_normal(depth, camera_tensor)

            photometric_loss, photometric_auxiliary = metric.photometric(rgb, target, lambda_dssim=float(loss_settings.lambda_dssim))
            distortion_loss, distortion_auxiliary = metric.depth_distortion(alpha_valid, distortion_map)
            normal_loss, normal_auxiliary = metric.normal_consistency(normal, depth_normal, alpha_valid)

            loss = photometric_loss + distortion_weight * distortion_loss + normal_weight * normal_loss
            loss.backward()

            if show_viewer:
                viewer.render_latest_and_publish(
                    gaussians=gaussians,
                    cameras=train_cameras,
                    background=background,
                    raster_settings=raster_settings,
                    step=step
                )
        
            optimizer.step()

            with torch.no_grad():
                densification_state.accumulate(
                    grad_ndc_xy=ndc_xy_dummy.grad,
                    radii=radius,
                    undo_batch_mean=True
                )
                
                densification.reset_opacity(
                    iteration=iteration,
                    gaussians=gaussians,
                    optimizer=optimizer,
                    report=densification_report,
                    densify_config=densify_config
                )

                densification.densify(
                    iteration=iteration,
                    gaussians=gaussians,
                    optimizer=optimizer,
                    state=densification_state,
                    report=densification_report,
                    scene_extent=scene_extent,
                    densify_config=densify_config
                )

                densification.pruning(
                    iteration=iteration,
                    gaussians=gaussians,
                    optimizer=optimizer,
                    state=densification_state,
                    report=densification_report,
                    scene_extent=scene_extent,
                    densify_config=densify_config
                )

                assertion.assert_gaussian_state(gaussians)
                assertion.assert_optimizer_state(gaussians, optimizer)
                assertion.assert_densification_state(gaussians.n, densification_state)

                if log_stats:
                    logger.log(
                        iteration=iteration,
                        gaussians=gaussians,
                        optimizer=optimizer,

                        loss=loss,
                        photometric_loss=photometric_loss,
                        photometric_auxiliary=photometric_auxiliary,
                        distortion_loss=distortion_loss,
                        distortion_auxiliary=distortion_auxiliary,
                        distortion_weight=distortion_weight,
                        normal_loss=normal_loss,
                        normal_auxiliary=normal_auxiliary,
                        normal_weight=normal_weight,

                        target=target,
                        rgb=rgb,

                        active_sh_degree=raster_settings.active_sh_degree,
                        densification_report=densification_report
                    )

            if iteration_settings.save_every > 0 and iteration % iteration_settings.save_every == 0:
                torch.save(
                    {
                        "step": iteration,
                        "xyz": gaussians.xyz.detach(),
                        "quat": gaussians.quat.detach(),
                        "log_scale": gaussians.log_scale.detach(),
                        "sh_coeffs": gaussians.sh_coeffs.detach(),
                        "opacity_logits": gaussians.opacity_logits.detach(),
                        "optimizer": optimizer.state_dict(),
                        "densification_grad_sum": densification_state.grad_sum,
                        "densification_count": densification_state.count,
                        "max_radii2d": densification_state.max_radii2d,
                        "sh_degree": raster_settings.max_sh_degree,
                        "active_sh_degree": raster_settings.active_sh_degree,
                        "dataset": str(config.base.dataset.use),
                        "dataset_metadata": dataset_split.metadata_id,
                        "dataset_metadata_sha256": dataset_split.metadata_sha256,
                    },
                    output_dir / f"checkpoint_{iteration:06d}.pt",
                )

    except KeyboardInterrupt:
        print("\nKilling all subprocesses...")
    finally:
        if viewer is not None and show_viewer:
            viewer.stop()
        if logger is not None and log_stats:
            logger.close()

            if log_viewer is not None and show_stats:
                log_viewer.stop()
